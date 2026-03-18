from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import pandas as pd
except Exception:  # pragma: no cover - необязательная зависимость для инференса
    pd = None  # type: ignore[assignment]

try:
    from .image_utils import image_to_tensor, load_grayscale_image
except ImportError:
    from image_utils import image_to_tensor, load_grayscale_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a left/right hip joint center localizer.")
    parser.add_argument("--boxes-csv", type=Path, default=Path("artifacts/joint_boxes_combined_trainwithoutbloks_v1.csv"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/runs/joint_center_localizer"),
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint for continuing center-localizer training.",
    )
    parser.add_argument(
        "--pretrained-features-from",
        type=Path,
        default=Path("artifacts/runs/joint_localizer_hybrid_all_normal_v1/best_model.pt"),
        help="Optional checkpoint used to initialize the conv backbone.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class JointCenterDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        image = load_grayscale_image(Path(row["raw_path"]))
        roi = image.crop((int(row["roi_x1"]), int(row["roi_y1"]), int(row["roi_x2"]), int(row["roi_y2"])))
        roi = roi.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        left_center_x = (float(row["left_roi_x1"]) + float(row["left_roi_x2"])) / 2.0
        left_center_y = (float(row["left_roi_y1"]) + float(row["left_roi_y2"])) / 2.0
        right_center_x = (float(row["right_roi_x1"]) + float(row["right_roi_x2"])) / 2.0
        right_center_y = (float(row["right_roi_y1"]) + float(row["right_roi_y2"])) / 2.0
        target = np.array(
            [
                left_center_x / float(row["roi_width"]),
                left_center_y / float(row["roi_height"]),
                right_center_x / float(row["roi_width"]),
                right_center_y / float(row["roi_height"]),
            ],
            dtype=np.float32,
        )

        image_tensor = torch.from_numpy(image_to_tensor(roi))
        target_tensor = torch.from_numpy(target)
        return image_tensor, target_tensor


class JointCenterLocalizerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(inputs))

    def load_feature_backbone(self, checkpoint_path: Path) -> bool:
        if not checkpoint_path.exists():
            return False
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        feature_weights = {
            key.replace("features.", "", 1): value
            for key, value in state_dict.items()
            if key.startswith("features.")
        }
        if not feature_weights:
            return False
        self.features.load_state_dict(feature_weights, strict=False)
        return True


def create_loaders(
    boxes: pd.DataFrame,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame]:
    train_frame = boxes.loc[boxes["split"] == "train"].reset_index(drop=True)
    val_frame = boxes.loc[boxes["split"] == "val"].reset_index(drop=True)
    if train_frame.empty or val_frame.empty:
        raise RuntimeError("Expected both train and val rows in the joint box file.")

    train_dataset = JointCenterDataset(train_frame, image_size=image_size)
    val_dataset = JointCenterDataset(val_frame, image_size=image_size)
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        train_frame,
        val_frame,
    )


def compute_batch_center_error(preds: torch.Tensor, targets: torch.Tensor) -> float:
    pred_pairs = preds.detach().cpu().numpy().reshape(-1, 2, 2)
    target_pairs = targets.detach().cpu().numpy().reshape(-1, 2, 2)
    distances = np.linalg.norm(pred_pairs - target_pairs, axis=2)
    return float(np.mean(distances))


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    losses: list[float] = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        preds = model(images)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    errors: list[float] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            loss = criterion(preds, targets)
            losses.append(float(loss.item()))
            errors.append(compute_batch_center_error(preds, targets))
    return float(np.mean(losses)), float(np.mean(errors))


def summarize_box_size_ratios(frame: pd.DataFrame) -> dict[str, float]:
    left_width_ratio = ((frame["left_roi_x2"] - frame["left_roi_x1"]) / frame["roi_width"]).median()
    left_height_ratio = ((frame["left_roi_y2"] - frame["left_roi_y1"]) / frame["roi_height"]).median()
    right_width_ratio = ((frame["right_roi_x2"] - frame["right_roi_x1"]) / frame["roi_width"]).median()
    right_height_ratio = ((frame["right_roi_y2"] - frame["right_roi_y1"]) / frame["roi_height"]).median()
    return {
        "left_box_width_ratio": float(left_width_ratio),
        "left_box_height_ratio": float(left_height_ratio),
        "right_box_width_ratio": float(right_width_ratio),
        "right_box_height_ratio": float(right_height_ratio),
    }


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    if pd is None:
        raise RuntimeError("Для обучения joint center localizer требуется pandas")
    args = parse_args()
    set_seed(args.seed)
    boxes = pd.read_csv(args.boxes_csv)

    train_loader, val_loader, train_frame, val_frame = create_loaders(
        boxes=boxes,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JointCenterLocalizerCNN().to(device)
    checkpoint_loaded = False
    pretrained_loaded = False
    if args.resume_from is not None and args.resume_from.exists():
        model.load_state_dict(torch.load(args.resume_from, map_location=device))
        checkpoint_loaded = True
    else:
        pretrained_loaded = model.load_feature_backbone(args.pretrained_features_from)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.SmoothL1Loss()

    best_error = float("inf")
    best_row: dict[str, float] | None = None
    history: list[dict[str, float]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Resume checkpoint loaded:", checkpoint_loaded)
    print("Pretrained backbone loaded:", pretrained_loaded)
    print("Train/val rows:", int(len(train_frame)), int(len(val_frame)))

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, device, optimizer, criterion)
        val_loss, val_center_error = evaluate(model, val_loader, device, criterion)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_center_error": val_center_error,
        }
        history.append(row)

        if val_center_error < best_error:
            best_error = val_center_error
            best_row = row
            torch.save(model.state_dict(), args.output_dir / "best_model.pt")

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_center_error={val_center_error:.4f}"
        )

    pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
    size_stats = summarize_box_size_ratios(train_frame)
    metrics = {
        "boxes_csv": str(args.boxes_csv),
        "epochs": args.epochs,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "pretrained_features_from": str(args.pretrained_features_from),
        "checkpoint_loaded": checkpoint_loaded,
        "pretrained_loaded": pretrained_loaded,
        "best_epoch": best_row,
        **size_stats,
    }
    save_json(args.output_dir / "metrics.json", metrics)
    print("Best center error:", best_error)
    print("Saved artifacts to:", args.output_dir)


if __name__ == "__main__":
    main()

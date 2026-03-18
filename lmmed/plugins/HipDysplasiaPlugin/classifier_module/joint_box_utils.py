from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

try:
    import pandas as pd
except Exception:  # pragma: no cover - необязательная зависимость
    pd = None  # type: ignore[assignment]

try:
    from .image_utils import box_from_ratios, image_to_tensor
    from .train_joint_center_localizer import JointCenterLocalizerCNN
    from .train_joint_localizer import JointLocalizerCNN
except ImportError:
    from image_utils import box_from_ratios, image_to_tensor
    from train_joint_center_localizer import JointCenterLocalizerCNN
    from train_joint_localizer import JointLocalizerCNN


def standardize_raw_path(raw_path: str | Path) -> str:
    return str(raw_path).replace("\\", "/")


def load_metrics_payload(weights_path: Path) -> dict[str, object]:
    metrics_path = weights_path.with_name("metrics.json")
    if not metrics_path.exists():
        return {}
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def resolve_image_size_from_metrics(weights_path: Path, manual_size: int | None, default: int = 256) -> int:
    if manual_size is not None:
        return manual_size
    image_size = load_metrics_payload(weights_path).get("image_size")
    if isinstance(image_size, int):
        return image_size
    return default


def resolve_crop_mode_from_metrics(weights_path: Path, manual_crop_mode: str | None, default: str = "pad") -> str:
    if manual_crop_mode is not None:
        return manual_crop_mode
    crop_mode = load_metrics_payload(weights_path).get("crop_mode")
    if crop_mode in {"pad", "square", "square_focus", "joint_center", "joint_center_focus"}:
        return str(crop_mode)
    return default


def resolve_joint_center_window_ratio_from_metrics(
    weights_path: Path,
    manual_ratio: float | None,
    default: float = 0.55,
) -> float:
    if manual_ratio is not None:
        return float(manual_ratio)
    ratio = load_metrics_payload(weights_path).get("joint_center_window_ratio")
    if isinstance(ratio, (float, int)):
        return float(ratio)
    return float(default)


def resolve_heuristic_profile_from_metrics(
    weights_path: Path,
    manual_profile: str | None,
    default: str = "default",
) -> str:
    if manual_profile is not None:
        return str(manual_profile)
    heuristic_profile = load_metrics_payload(weights_path).get("heuristic_profile")
    if isinstance(heuristic_profile, str) and heuristic_profile:
        return heuristic_profile
    return default


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((int(x1), int(x2)))
    y1, y2 = sorted((int(y1), int(y2)))
    x1 = max(0, min(x1, width - 2))
    y1 = max(0, min(y1, height - 2))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return x1, y1, x2, y2


def normalized_to_box(coords: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = coords.tolist()
    return clamp_box(
        (
            int(float(x1) * width),
            int(float(y1) * height),
            int(float(x2) * width),
            int(float(y2) * height),
        ),
        width,
        height,
    )


def row_to_boxes(row: object) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    return (
        (
            int(row["left_x1"]),  # type: ignore[index]
            int(row["left_y1"]),  # type: ignore[index]
            int(row["left_x2"]),  # type: ignore[index]
            int(row["left_y2"]),  # type: ignore[index]
        ),
        (
            int(row["right_x1"]),  # type: ignore[index]
            int(row["right_y1"]),  # type: ignore[index]
            int(row["right_x2"]),  # type: ignore[index]
            int(row["right_y2"]),  # type: ignore[index]
        ),
    )


def load_joint_box_index(csv_path: Path) -> dict[str, dict[str, object]]:
    if pd is None:
        raise RuntimeError("Для чтения joint_boxes_csv классификатору требуется pandas")
    frame = pd.read_csv(csv_path)
    frame["raw_path"] = frame["raw_path"].map(standardize_raw_path)
    return {
        str(row["raw_path"]): row.to_dict()
        for _, row in frame.iterrows()
    }


def _is_center_localizer_metrics(payload: dict[str, object]) -> bool:
    best_epoch = payload.get("best_epoch")
    return (
        isinstance(best_epoch, dict)
        and "val_center_error" in best_epoch
        and "left_box_width_ratio" in payload
        and "right_box_width_ratio" in payload
    )


def _is_center_localizer_state_dict(state_dict: dict[str, object]) -> bool:
    for key in ("head.6.weight", "head.6.bias"):
        tensor = state_dict.get(key)
        if isinstance(tensor, torch.Tensor) and tensor.shape[0] == 4:
            return True
    return False


def load_joint_localizer(weights_path: Path, device: torch.device) -> JointLocalizerCNN | JointCenterLocalizerCNN:
    metrics_payload = load_metrics_payload(weights_path)
    state_dict = torch.load(weights_path, map_location=device)
    is_center_localizer = _is_center_localizer_metrics(metrics_payload) or _is_center_localizer_state_dict(state_dict)
    if is_center_localizer:
        model = JointCenterLocalizerCNN().to(device)
        model._center_box_stats = {  # type: ignore[attr-defined]
            "left_box_width_ratio": float(metrics_payload.get("left_box_width_ratio", 0.42)),
            "left_box_height_ratio": float(metrics_payload.get("left_box_height_ratio", 0.62)),
            "right_box_width_ratio": float(metrics_payload.get("right_box_width_ratio", 0.42)),
            "right_box_height_ratio": float(metrics_payload.get("right_box_height_ratio", 0.62)),
        }
    else:
        model = JointLocalizerCNN().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_joint_boxes(
    image: Image.Image,
    model: JointLocalizerCNN | JointCenterLocalizerCNN,
    image_size: int,
    device: torch.device,
) -> dict[str, object]:
    roi_box = box_from_ratios(image.width, image.height, 0.12, 0.18, 0.88, 0.95)
    roi_original = image.crop(roi_box)
    roi_tensor_image = roi_original.resize((image_size, image_size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(image_to_tensor(roi_tensor_image)).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(tensor)[0].cpu().numpy()

    if isinstance(model, JointCenterLocalizerCNN):
        box_stats = getattr(model, "_center_box_stats", {})
        left_width_ratio = float(box_stats.get("left_box_width_ratio", 0.42))
        left_height_ratio = float(box_stats.get("left_box_height_ratio", 0.62))
        right_width_ratio = float(box_stats.get("right_box_width_ratio", 0.42))
        right_height_ratio = float(box_stats.get("right_box_height_ratio", 0.62))
        left_center_x = float(np.clip(pred[0], 0.0, 1.0)) * roi_original.width
        left_center_y = float(np.clip(pred[1], 0.0, 1.0)) * roi_original.height
        right_center_x = float(np.clip(pred[2], 0.0, 1.0)) * roi_original.width
        right_center_y = float(np.clip(pred[3], 0.0, 1.0)) * roi_original.height
        left_roi_box = clamp_box(
            (
                int(round(left_center_x - (roi_original.width * left_width_ratio) / 2.0)),
                int(round(left_center_y - (roi_original.height * left_height_ratio) / 2.0)),
                int(round(left_center_x + (roi_original.width * left_width_ratio) / 2.0)),
                int(round(left_center_y + (roi_original.height * left_height_ratio) / 2.0)),
            ),
            roi_original.width,
            roi_original.height,
        )
        right_roi_box = clamp_box(
            (
                int(round(right_center_x - (roi_original.width * right_width_ratio) / 2.0)),
                int(round(right_center_y - (roi_original.height * right_height_ratio) / 2.0)),
                int(round(right_center_x + (roi_original.width * right_width_ratio) / 2.0)),
                int(round(right_center_y + (roi_original.height * right_height_ratio) / 2.0)),
            ),
            roi_original.width,
            roi_original.height,
        )
    else:
        left_roi_box = normalized_to_box(pred[:4], roi_original.width, roi_original.height)
        right_roi_box = normalized_to_box(pred[4:], roi_original.width, roi_original.height)

    roi_x1, roi_y1, roi_x2, roi_y2 = roi_box
    left_box = (
        roi_x1 + left_roi_box[0],
        roi_y1 + left_roi_box[1],
        roi_x1 + left_roi_box[2],
        roi_y1 + left_roi_box[3],
    )
    right_box = (
        roi_x1 + right_roi_box[0],
        roi_y1 + right_roi_box[1],
        roi_x1 + right_roi_box[2],
        roi_y1 + right_roi_box[3],
    )

    return {
        "roi_box": roi_box,
        "roi_width": roi_original.width,
        "roi_height": roi_original.height,
        "left_box": left_box,
        "right_box": right_box,
        "left_roi_box": left_roi_box,
        "right_roi_box": right_roi_box,
        "normalized_pred": pred.tolist(),
    }


def draw_joint_boxes_on_image(
    image: Image.Image,
    left_box: tuple[int, int, int, int],
    right_box: tuple[int, int, int, int],
    active: str | None = None,
) -> Image.Image:
    canvas = image.convert("RGB")
    drawer = ImageDraw.Draw(canvas)

    left_color = (255, 215, 0) if active == "left" else (80, 255, 120)
    right_color = (255, 215, 0) if active == "right" else (80, 255, 120)
    drawer.rectangle(left_box, outline=left_color, width=4)
    drawer.rectangle(right_box, outline=right_color, width=4)
    return canvas


def build_prediction_panel(
    original: Image.Image,
    left_crop: Image.Image,
    right_crop: Image.Image,
    title_left: str = "Left joint crop",
    title_right: str = "Right joint crop",
) -> Image.Image:
    font = ImageFont.load_default()
    margin = 18
    label_height = 26
    crop_width = max(left_crop.width, right_crop.width)
    crop_height = max(left_crop.height, right_crop.height)
    canvas_width = original.width + crop_width + margin * 3
    canvas_height = max(original.height, crop_height * 2 + label_height * 2 + margin) + margin * 2
    canvas = Image.new("RGB", (canvas_width, canvas_height), color=(18, 18, 18))
    drawer = ImageDraw.Draw(canvas)

    placements = [
        ("Original + boxes", original, (margin, margin + label_height)),
        (title_left, left_crop, (original.width + margin * 2, margin + label_height)),
        (title_right, right_crop, (original.width + margin * 2, margin + crop_height + margin + label_height * 2)),
    ]
    for title, image, (x, y) in placements:
        drawer.text((x, y - label_height + 4), title, fill=(240, 240, 240), font=font)
        canvas.paste(image, (x, y))
    return canvas

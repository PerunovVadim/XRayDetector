from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

try:
    from .dual_branch_classifier import DualBranchHipClassifier
    from .dual_branch_inference_utils import predict_probability_with_offsets
    from .image_utils import build_tta_offsets, extract_hip_joint_view_info, load_grayscale_image
    from .joint_box_utils import (
        load_joint_box_index,
        load_joint_localizer,
        predict_joint_boxes,
        resolve_crop_mode_from_metrics,
        resolve_heuristic_profile_from_metrics,
        resolve_image_size_from_metrics,
        resolve_joint_center_window_ratio_from_metrics,
        row_to_boxes,
        standardize_raw_path,
    )
except ImportError:
    from dual_branch_classifier import DualBranchHipClassifier
    from dual_branch_inference_utils import predict_probability_with_offsets
    from image_utils import build_tta_offsets, extract_hip_joint_view_info, load_grayscale_image
    from joint_box_utils import (
        load_joint_box_index,
        load_joint_localizer,
        predict_joint_boxes,
        resolve_crop_mode_from_metrics,
        resolve_heuristic_profile_from_metrics,
        resolve_image_size_from_metrics,
        resolve_joint_center_window_ratio_from_metrics,
        row_to_boxes,
        standardize_raw_path,
    )


def _resolve_default_artifacts_dir() -> Path:
    override = os.getenv("CLASSIFIER_MODULE_ARTIFACTS_DIR")
    if override:
        return Path(override).expanduser().resolve()

    package_root = Path(__file__).resolve().parent
    candidates = [
        package_root / "artifacts",
        package_root.parent / "artifacts",
        package_root.parent.parent / "artifacts",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = _resolve_default_artifacts_dir()
DEFAULT_RUNS_DIR = PACKAGE_ROOT / "runs" if (PACKAGE_ROOT / "runs").exists() else DEFAULT_ARTIFACTS_DIR / "runs"
DEFAULT_PREDICTIONS_DIR = PACKAGE_ROOT / "predictions"
DEFAULT_WEIGHTS = DEFAULT_RUNS_DIR / "dual_branch_square_translate_consistency_neg125_v1" / "best_model.pt"
DEFAULT_JOINT_BOXES_CSV: Path | None = None
DEFAULT_THRESHOLD_REPORT = (
    PACKAGE_ROOT / "eval" / "dual_branch_square_translate_consistency_neg125_v1" / "val_report.json"
)
if not DEFAULT_THRESHOLD_REPORT.exists():
    fallback_threshold_report = (
        DEFAULT_ARTIFACTS_DIR / "eval" / "dual_branch_square_translate_consistency_neg125_v1" / "val_report.json"
    )
    DEFAULT_THRESHOLD_REPORT = fallback_threshold_report if fallback_threshold_report.exists() else None
DEFAULT_LOCALIZER_WEIGHTS = (
    DEFAULT_RUNS_DIR / "joint_center_localizer_combined_trainwithoutbloks_v1" / "best_model.pt"
)


@dataclass(slots=True)
class DualBranchPredictConfig:
    weights: Path = DEFAULT_WEIGHTS
    secondary_weights: Path | None = None
    primary_model_weight: float = 1.0
    secondary_model_weight: float = 0.0
    probability_fusion_mode: str = "weighted_mean"
    image_size: int | None = None
    crop_mode: str | None = None
    joint_center_window_ratio: float | None = None
    heuristic_profile: str | None = None
    tta_views: int = 1
    tta_shift_ratio: float = 0.12
    margin_ratio: float = 0.12
    secondary_margin_ratio: float | None = None
    joint_boxes_csv: Path | None = DEFAULT_JOINT_BOXES_CSV
    localizer_weights: Path | None = DEFAULT_LOCALIZER_WEIGHTS
    localizer_image_size: int | None = None
    secondary_joint_boxes_csv: Path | None = None
    secondary_localizer_weights: Path | None = None
    secondary_localizer_image_size: int | None = None
    secondary_heuristic_profile: str | None = None
    threshold: float | None = None
    threshold_report: Path | None = DEFAULT_THRESHOLD_REPORT


def load_model(weights_path: Path, device: torch.device) -> DualBranchHipClassifier:
    model = DualBranchHipClassifier().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def resolve_threshold(manual_threshold: float | None, threshold_report: Path | None) -> float:
    if manual_threshold is not None:
        return float(manual_threshold)
    if threshold_report and threshold_report.exists():
        payload = json.loads(threshold_report.read_text(encoding="utf-8"))
        threshold = payload.get("recommended_threshold")
        if isinstance(threshold, (float, int)):
            return float(threshold)
        metrics = payload.get("best_threshold_by_accuracy")
        if isinstance(metrics, dict):
            threshold = metrics.get("threshold")
            if isinstance(threshold, (float, int)):
                return float(threshold)
    return 0.5


class DualBranchPredictor:
    def __init__(self, config: DualBranchPredictConfig | None = None) -> None:
        self.config = config or DualBranchPredictConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.weights_path = Path(self.config.weights).resolve()
        self.image_size = resolve_image_size_from_metrics(self.weights_path, self.config.image_size, default=160)
        self.crop_mode = resolve_crop_mode_from_metrics(self.weights_path, self.config.crop_mode, default="square")
        self.heuristic_profile = resolve_heuristic_profile_from_metrics(
            self.weights_path,
            self.config.heuristic_profile,
            default="default",
        )
        self.joint_center_window_ratio = resolve_joint_center_window_ratio_from_metrics(
            self.weights_path,
            self.config.joint_center_window_ratio,
            default=0.55,
        )

        self.secondary_weights_path = (
            Path(self.config.secondary_weights).resolve() if self.config.secondary_weights is not None else None
        )
        self.secondary_branch_requested = any(
            value is not None
            for value in (
                self.config.secondary_weights,
                self.config.secondary_joint_boxes_csv,
                self.config.secondary_localizer_weights,
                self.config.secondary_heuristic_profile,
            )
        )
        self.secondary_source_overridden = any(
            value is not None
            for value in (
                self.config.secondary_joint_boxes_csv,
                self.config.secondary_localizer_weights,
                self.config.secondary_heuristic_profile,
            )
        )
        self.secondary_image_size = (
            resolve_image_size_from_metrics(
                self.secondary_weights_path,
                self.config.image_size,
                default=self.image_size,
            )
            if self.secondary_weights_path is not None
            else None
        )
        self.secondary_crop_mode = (
            resolve_crop_mode_from_metrics(
                self.secondary_weights_path,
                self.config.crop_mode,
                default=self.crop_mode,
            )
            if self.secondary_weights_path is not None
            else None
        )
        self.secondary_joint_center_window_ratio = (
            resolve_joint_center_window_ratio_from_metrics(
                self.secondary_weights_path,
                self.config.joint_center_window_ratio,
                default=self.joint_center_window_ratio,
            )
            if self.secondary_weights_path is not None
            else None
        )
        self.secondary_heuristic_profile = resolve_heuristic_profile_from_metrics(
            self.secondary_weights_path if self.secondary_weights_path is not None else self.weights_path,
            self.config.secondary_heuristic_profile,
            default=self.heuristic_profile,
        )
        threshold_report = (
            Path(self.config.threshold_report).resolve() if self.config.threshold_report is not None else None
        )
        self.threshold = resolve_threshold(self.config.threshold, threshold_report)
        self.offsets = build_tta_offsets(self.config.tta_views, self.config.tta_shift_ratio)

        self.model = load_model(self.weights_path, self.device)
        self.secondary_model = (
            load_model(self.secondary_weights_path, self.device)
            if self.secondary_weights_path is not None
            else (self.model if self.secondary_branch_requested else None)
        )

        self.primary_joint_boxes_csv = (
            Path(self.config.joint_boxes_csv).resolve() if self.config.joint_boxes_csv is not None else None
        )
        self.primary_joint_box_index = (
            load_joint_box_index(self.primary_joint_boxes_csv)
            if self.primary_joint_boxes_csv is not None and self.primary_joint_boxes_csv.exists()
            else None
        )
        self.primary_localizer_weights = (
            Path(self.config.localizer_weights).resolve() if self.config.localizer_weights is not None else None
        )
        self.primary_localizer = (
            load_joint_localizer(self.primary_localizer_weights, self.device)
            if self.primary_localizer_weights is not None and self.primary_localizer_weights.exists()
            else None
        )

        self.secondary_joint_boxes_csv = self._resolve_secondary_joint_boxes_csv()
        self.secondary_joint_box_index = self._load_secondary_joint_box_index()
        self.secondary_localizer_weights = self._resolve_secondary_localizer_weights()
        self.secondary_localizer_image_size = self._resolve_secondary_localizer_image_size()
        self.secondary_localizer = self._load_secondary_localizer()

    def _resolve_secondary_joint_boxes_csv(self) -> Path | None:
        if self.secondary_model is None:
            return None
        if self.config.secondary_joint_boxes_csv is not None:
            return Path(self.config.secondary_joint_boxes_csv).resolve()
        if self.secondary_source_overridden:
            return None
        return self.primary_joint_boxes_csv

    def _load_secondary_joint_box_index(self) -> dict[str, dict[str, object]] | None:
        if self.secondary_joint_boxes_csv is None or not self.secondary_joint_boxes_csv.exists():
            return None
        if self.secondary_joint_boxes_csv == self.primary_joint_boxes_csv:
            return self.primary_joint_box_index
        return load_joint_box_index(self.secondary_joint_boxes_csv)

    def _resolve_secondary_localizer_weights(self) -> Path | None:
        if self.secondary_model is None:
            return None
        if self.config.secondary_localizer_weights is not None:
            return Path(self.config.secondary_localizer_weights).resolve()
        if self.secondary_source_overridden:
            return None
        return self.primary_localizer_weights

    def _resolve_secondary_localizer_image_size(self) -> int | None:
        if self.secondary_model is None:
            return None
        if self.config.secondary_localizer_image_size is not None:
            return int(self.config.secondary_localizer_image_size)
        if self.secondary_source_overridden:
            return None
        return self.config.localizer_image_size

    def _load_secondary_localizer(self):
        if self.secondary_localizer_weights is None or not self.secondary_localizer_weights.exists():
            return None
        if self.secondary_localizer_weights == self.primary_localizer_weights:
            return self.primary_localizer
        return load_joint_localizer(self.secondary_localizer_weights, self.device)

    def resolve_boxes(
        self,
        image_path: Path | None,
        original_image,
        *,
        joint_box_index: dict[str, dict[str, object]] | None,
        localizer,
        localizer_weights: Path | None,
        localizer_image_size: int | None,
        heuristic_profile: str,
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], str]:
        if joint_box_index is not None and image_path is not None:
            image_key = standardize_raw_path(image_path)
            try:
                image_key = standardize_raw_path(image_path.relative_to(Path.cwd()))
            except ValueError:
                pass
            row = joint_box_index.get(image_key)
            if row is not None:
                left_box, right_box = row_to_boxes(row)
                return left_box, right_box, "joint_boxes_csv"

        if localizer is not None and localizer_weights is not None:
            localizer_size = resolve_image_size_from_metrics(localizer_weights, localizer_image_size, default=256)
            prediction = predict_joint_boxes(original_image, localizer, image_size=localizer_size, device=self.device)
            return prediction["left_box"], prediction["right_box"], "localizer"

        _, fallback_meta = extract_hip_joint_view_info(original_image, heuristic_profile=heuristic_profile)
        return (
            tuple(int(v) for v in fallback_meta["left_box"]),
            tuple(int(v) for v in fallback_meta["right_box"]),
            f"heuristic_fallback:{heuristic_profile}",
        )

    def predict_image(self, original_image, *, image_path: str | Path | None = None) -> dict[str, object]:
        resolved_image_path = Path(image_path).resolve() if image_path is not None else None
        left_box, right_box, box_source = self.resolve_boxes(
            resolved_image_path,
            original_image,
            joint_box_index=self.primary_joint_box_index,
            localizer=self.primary_localizer,
            localizer_weights=self.primary_localizer_weights,
            localizer_image_size=self.config.localizer_image_size,
            heuristic_profile=self.heuristic_profile,
        )

        secondary_left_box = None
        secondary_right_box = None
        secondary_box_source = None
        if self.secondary_model is not None:
            secondary_left_box, secondary_right_box, secondary_box_source = self.resolve_boxes(
                resolved_image_path,
                original_image,
                joint_box_index=self.secondary_joint_box_index,
                localizer=self.secondary_localizer,
                localizer_weights=self.secondary_localizer_weights,
                localizer_image_size=self.secondary_localizer_image_size,
                heuristic_profile=self.secondary_heuristic_profile,
            )

        primary_probability = predict_probability_with_offsets(
            self.model,
            original_image,
            left_box,
            right_box,
            self.image_size,
            crop_mode=self.crop_mode,
            device=self.device,
            offsets=self.offsets,
            margin_x_ratio=self.config.margin_ratio,
            margin_y_ratio=self.config.margin_ratio,
            joint_center_window_ratio=self.joint_center_window_ratio,
        )
        probability = primary_probability
        secondary_probability = None
        if self.secondary_model is not None and secondary_left_box is not None and secondary_right_box is not None:
            secondary_margin_ratio = (
                float(self.config.secondary_margin_ratio)
                if self.config.secondary_margin_ratio is not None
                else float(self.config.margin_ratio)
            )
            secondary_probability = predict_probability_with_offsets(
                self.secondary_model,
                original_image,
                secondary_left_box,
                secondary_right_box,
                int(self.secondary_image_size if self.secondary_image_size is not None else self.image_size),
                crop_mode=str(self.secondary_crop_mode if self.secondary_crop_mode is not None else self.crop_mode),
                device=self.device,
                offsets=self.offsets,
                margin_x_ratio=secondary_margin_ratio,
                margin_y_ratio=secondary_margin_ratio,
                joint_center_window_ratio=float(
                    self.secondary_joint_center_window_ratio
                    if self.secondary_joint_center_window_ratio is not None
                    else self.joint_center_window_ratio
                ),
            )
            if self.config.probability_fusion_mode == "max":
                probability = max(primary_probability, secondary_probability)
            else:
                total_weight = float(self.config.primary_model_weight + self.config.secondary_model_weight)
                if total_weight <= 0.0:
                    raise RuntimeError("primary_model_weight + secondary_model_weight must be > 0.")
                probability = (
                    float(self.config.primary_model_weight) * primary_probability
                    + float(self.config.secondary_model_weight) * secondary_probability
                ) / total_weight

        predicted_label = int(probability >= self.threshold)
        return {
            "image_path": str(resolved_image_path) if resolved_image_path is not None else "",
            "weights_path": str(self.weights_path),
            "image_size": self.image_size,
            "crop_mode": self.crop_mode,
            "heuristic_profile": self.heuristic_profile,
            "joint_center_window_ratio": self.joint_center_window_ratio,
            "margin_ratio": self.config.margin_ratio,
            "secondary_weights_path": str(self.secondary_weights_path) if self.secondary_weights_path is not None else None,
            "secondary_image_size": self.secondary_image_size,
            "secondary_crop_mode": self.secondary_crop_mode,
            "secondary_joint_center_window_ratio": self.secondary_joint_center_window_ratio,
            "secondary_heuristic_profile": self.secondary_heuristic_profile if self.secondary_model is not None else None,
            "secondary_margin_ratio": self.config.secondary_margin_ratio,
            "primary_model_weight": self.config.primary_model_weight,
            "secondary_model_weight": self.config.secondary_model_weight,
            "probability_fusion_mode": self.config.probability_fusion_mode,
            "tta_views": self.config.tta_views,
            "tta_shift_ratio": self.config.tta_shift_ratio,
            "threshold": self.threshold,
            "probability_pathology": probability,
            "primary_probability_pathology": primary_probability,
            "secondary_probability_pathology": secondary_probability,
            "predicted_label": predicted_label,
            "predicted_label_name": "pathology" if predicted_label == 1 else "normal",
            "left_box": left_box,
            "right_box": right_box,
            "box_source": box_source,
            "secondary_left_box": secondary_left_box,
            "secondary_right_box": secondary_right_box,
            "secondary_box_source": secondary_box_source,
        }

    def predict(self, image_path: str | Path) -> dict[str, object]:
        resolved_image_path = Path(image_path).resolve()
        original_image = load_grayscale_image(resolved_image_path)
        return self.predict_image(original_image, image_path=resolved_image_path)


def save_prediction_payload(payload: dict[str, object], output_json: str | Path) -> Path:
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path

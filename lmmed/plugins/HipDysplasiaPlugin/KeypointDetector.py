"""Детектор ландмарок, работающий с контрактом `MedicalImage` ядра."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover - необязательная зависимость
    Image = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - необязательная зависимость
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    import timm
except Exception:  # pragma: no cover - необязательная зависимость
    timm = None  # type: ignore[assignment]

from lmmed.core.models import DicomImageMetadata, LineOverlay, MedicalImage, MetricResult, PointOverlay, TextOverlay

from .MetricCalculator import calculate_landmark_metrics

_RGB_TO_GRAY = np.array([0.299, 0.587, 0.114], dtype=np.float32)


@dataclass(slots=True, frozen=True)
class LandmarkDetectionOutput:
    """Результат детекции в терминах примитивов визуализации."""

    points: tuple[PointOverlay, ...]
    lines: tuple[LineOverlay, ...]
    labels: tuple[TextOverlay, ...]
    coords_px: tuple[tuple[float, float], ...]


class LandmarkDetector:
    """Легковесный детектор анатомических ландмарок."""

    DEFAULT_NUM_KEYPOINTS = 4
    DEFAULT_IMG_SIZE = 512

    POINT_COLOR = "#d32f2f"
    POINT_FILL = "#ffffff"
    LINE_COLOR = "#f59e0b"
    LABEL_COLOR = "#0f172a"
    LINE_CONNECTIONS = ((0, 1), (0, 2), (2, 3))

    def __init__(
        self,
        model_path: str | Path | None = "best_model_efficientnet.pth",
        device: str | None = None,
        num_keypoints: int = DEFAULT_NUM_KEYPOINTS,
        img_size: int = DEFAULT_IMG_SIZE,
        backbone_name: str = "tf_efficientnetv2_m",
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.device = device or ("cuda" if torch is not None and torch.cuda.is_available() else "cpu")
        self.num_keypoints = num_keypoints
        self.img_size = img_size
        self.backbone_name = backbone_name

        self._model: nn.Module | None = None
        self._loaded = False

    def load(self) -> None:
        """Загружает модель в память."""
        if self._loaded:
            return

        self._require_runtime_dependencies()
        if self.model_path is None:
            raise RuntimeError(
                "Не задан путь к весам модели ландмарок. "
                "Укажите его при создании плагина или через переменную окружения "
                "`LMMED_LANDMARK_MODEL_PATH`."
            )
        if not self.model_path.exists():
            raise RuntimeError(f"Файл весов модели не найден: {self.model_path}")

        model = self._build_model()
        try:
            state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
        except TypeError:
            state_dict = torch.load(self.model_path, map_location=self.device)

        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        state_dict = {str(key).replace("module.", ""): value for key, value in state_dict.items()}

        model.load_state_dict(state_dict)
        model.to(self.device).eval()

        self._model = model
        self._loaded = True

    def _require_runtime_dependencies(self) -> None:
        missing: list[str] = []
        if torch is None or nn is None:
            missing.append("torch")
        if timm is None:
            missing.append("timm")
        if Image is None:
            missing.append("Pillow")
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(f"Для запуска детектора ландмарок не хватает зависимостей: {names}")

    def _build_model(self) -> nn.Module:
        """Создаёт архитектуру модели, совместимую с сохранёнными весами."""
        if nn is None or timm is None:
            raise RuntimeError("Модель ландмарок недоступна без зависимостей torch и timm")

        class LandmarkEfficientNetRegressor(nn.Module):
            def __init__(self, num_kp: int, backbone: str, pretrained: bool = False) -> None:
                super().__init__()
                self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=False)
                in_features = self.backbone.num_features
                self.backbone.classifier = nn.Identity()
                self.regressor = nn.Sequential(
                    nn.Linear(in_features, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(512, num_kp * 2),
                )

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                features = self.backbone(inputs)
                return self.regressor(features)

        return LandmarkEfficientNetRegressor(
            num_kp=self.num_keypoints,
            backbone=self.backbone_name,
            pretrained=False,
        )

    def _preprocess(self, image: np.ndarray) -> tuple[torch.Tensor, dict[str, float | tuple[int, int]]]:
        if torch is None:
            raise RuntimeError("Для предобработки требуется torch")
        if image.ndim != 2:
            raise ValueError("Ожидалось двумерное градационное изображение")

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("Некорректный размер изображения")

        if Image is None:
            raise RuntimeError("Для предобработки изображений требуется Pillow")

        uint8_image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8, copy=False)
        pil_image = Image.fromarray(uint8_image, mode="L")
        resized = pil_image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        resized_array = np.asarray(resized, dtype=np.float32) / 255.0

        rgb = np.repeat(resized_array[..., None], 3, axis=2)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (rgb - mean) / std

        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float().contiguous()
        meta: dict[str, float | tuple[int, int]] = {
            "orig_size": (width, height),
            "scale_x": self.img_size / float(width),
            "scale_y": self.img_size / float(height),
        }
        return tensor, meta

    def _postprocess(self, pred: torch.Tensor, meta: dict[str, float | tuple[int, int]]) -> np.ndarray:
        coords = pred.view(-1, 2).cpu().numpy()
        coords = coords * self.img_size
        coords[:, 0] /= float(meta["scale_x"])
        coords[:, 1] /= float(meta["scale_y"])
        return coords

    def _predict(self, img_tensor: torch.Tensor, use_tta: bool = True) -> torch.Tensor:
        if torch is None:
            raise RuntimeError("Для инференса требуется torch")
        if self._model is None:
            raise RuntimeError("Модель детектора не загружена")

        self._model.eval()
        inputs = img_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self._model(inputs)
            if use_tta:
                flipped_inputs = torch.flip(inputs, dims=[3])
                flipped_output = self._model(flipped_inputs)
                flipped_output = flipped_output.view(-1, self.num_keypoints, 2)
                flipped_output[:, :, 0] = 1.0 - flipped_output[:, :, 0]
                flipped_output = flipped_output.view(-1, self.num_keypoints * 2)
                output = (output + flipped_output) / 2
        return output.squeeze(0).cpu()

    def _make_primitives(
        self,
        coords: np.ndarray,
        point_radius: float = 6.0,
        line_width: float = 3.0,
        font_size: float = 16.0,
    ) -> LandmarkDetectionOutput:
        points = tuple(
            PointOverlay(
                x=float(x),
                y=float(y),
                radius=point_radius,
                color=self.POINT_COLOR,
                fill_color=self.POINT_FILL,
                stroke_width=2.0,
            )
            for x, y in coords
        )

        lines: list[LineOverlay] = []
        for start_index, end_index in self.LINE_CONNECTIONS:
            if start_index >= len(coords) or end_index >= len(coords):
                continue
            x1, y1 = coords[start_index]
            x2, y2 = coords[end_index]
            lines.append(
                LineOverlay(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    color=self.LINE_COLOR,
                    stroke_width=line_width,
                )
            )

        labels = tuple(
            TextOverlay(
                x=float(x) + 12.0,
                y=float(y) - 12.0,
                text=str(index + 1),
                color=self.LABEL_COLOR,
                font_size=font_size,
            )
            for index, (x, y) in enumerate(coords)
        )

        coords_px = tuple((float(x), float(y)) for x, y in coords)
        return LandmarkDetectionOutput(
            points=points,
            lines=tuple(lines),
            labels=labels,
            coords_px=coords_px,
        )

    def detect(
        self,
        image: MedicalImage,
        use_tta: bool = True,
        clip_to_image: bool = True,
    ) -> LandmarkDetectionOutput:
        """Выполняет детекцию и возвращает примитивы визуализации."""
        if not self._loaded:
            self.load()

        grayscale = _medical_image_to_gray(image)
        tensor, meta = self._preprocess(grayscale)
        output = self._predict(tensor, use_tta=use_tta)
        coords = self._postprocess(output, meta)

        if clip_to_image:
            width, height = meta["orig_size"]
            coords[:, 0] = np.clip(coords[:, 0], 0.0, max(0.0, float(width) - 1.0))
            coords[:, 1] = np.clip(coords[:, 1], 0.0, max(0.0, float(height) - 1.0))

        return self._make_primitives(coords)

    def build_metrics(
        self,
        image: MedicalImage,
        coords_px: tuple[tuple[float, float], ...],
    ) -> list[MetricResult]:
        """Рассчитывает метрики для уже найденных координат."""
        return calculate_landmark_metrics(coords_px, image)

    @property
    def ready(self) -> bool:
        return self._loaded and self._model is not None


def _medical_image_to_gray(image: MedicalImage) -> np.ndarray:
    pixel_matrix = image.pixel_matrix
    size = image.size
    if pixel_matrix is None or size is None:
        raise ValueError("Медицинское изображение не содержит пиксельную матрицу")

    channels = max(1, int(pixel_matrix.channels))
    dtype = _numpy_dtype(pixel_matrix.data_type)
    values = np.frombuffer(pixel_matrix.values, dtype=dtype)
    expected = size.width * size.height * channels
    if values.size < expected:
        raise ValueError("Буфер пиксельной матрицы меньше заявленного размера изображения")
    values = values[:expected]

    if channels == 1:
        scalar = values.reshape((size.height, size.width))
        if image.metadata.dicom is not None:
            return _normalize_dicom_scalar(scalar, image.metadata.dicom)
        return _normalize_scalar(scalar)

    array = values.reshape((size.height, size.width, channels)).astype(np.float32, copy=False)
    return _normalize_multichannel(array)


def _normalize_multichannel(array: np.ndarray) -> np.ndarray:
    if array.shape[2] == 1:
        return _normalize_scalar(array[..., 0])

    rgb = array[..., :3]
    gray = np.tensordot(rgb, _RGB_TO_GRAY, axes=([-1], [0]))
    return _normalize_scalar(gray)


def _normalize_dicom_scalar(array: np.ndarray, dicom: DicomImageMetadata) -> np.ndarray:
    bits_allocated = dicom.bits_allocated or (np.dtype(array.dtype).itemsize * 8)
    bits_stored = dicom.bits_stored or bits_allocated

    if bits_stored < bits_allocated:
        mask = (1 << bits_stored) - 1
        working = array.astype(np.int32, copy=False) & mask
        if dicom.pixel_representation:
            sign_bit = 1 << (bits_stored - 1)
            signed_range = 1 << bits_stored
            working = np.where(working & sign_bit, working - signed_range, working)
        float_array = working.astype(np.float32, copy=False)
    else:
        float_array = array.astype(np.float32, copy=False)

    if dicom.rescale_slope not in (None, 1.0):
        float_array = float_array * float(dicom.rescale_slope)
    if dicom.rescale_intercept not in (None, 0.0):
        float_array = float_array + float(dicom.rescale_intercept)

    if dicom.window_center is not None and dicom.window_width not in (None, 0.0, 1.0):
        low = float(dicom.window_center) - 0.5 - (float(dicom.window_width) - 1.0) / 2.0
        high = float(dicom.window_center) - 0.5 + (float(dicom.window_width) - 1.0) / 2.0
    else:
        low = float(np.min(float_array))
        high = float(np.max(float_array))
        if np.isclose(low, high):
            high = low + 1.0

    normalized = np.clip((float_array - low) / max(high - low, 1e-6), 0.0, 1.0)
    if dicom.photometric_interpretation.upper() == "MONOCHROME1":
        normalized = 1.0 - normalized
    return normalized.astype(np.float32, copy=False)


def _normalize_scalar(array: np.ndarray) -> np.ndarray:
    working = array.astype(np.float32, copy=False)
    low = float(np.min(working))
    high = float(np.max(working))
    if np.isclose(low, high):
        return np.zeros_like(working, dtype=np.float32)
    return ((working - low) / (high - low)).astype(np.float32, copy=False)


def _numpy_dtype(data_type: str) -> np.dtype:
    return {
        "uint8": np.uint8,
        "int8": np.int8,
        "uint16": np.uint16,
        "uint16_le": np.dtype("<u2"),
        "uint16_be": np.dtype(">u2"),
        "int16": np.int16,
        "int32": np.int32,
        "float32": np.float32,
        "bytes": np.uint8,
    }.get(data_type, np.uint8)


__all__ = ["LandmarkDetector", "LandmarkDetectionOutput"]

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import numpy as np
from PIL import Image, ImageOps

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except Exception:  # pragma: no cover - необязательная зависимость
    pydicom = None  # type: ignore[assignment]
    apply_voi_lut = None  # type: ignore[assignment]

try:
    from .dual_branch_predictor import DualBranchPredictConfig, DualBranchPredictor
    from .image_utils import IMAGE_SUFFIXES, normalize_array_to_uint8
except ImportError:
    from dual_branch_predictor import DualBranchPredictConfig, DualBranchPredictor
    from image_utils import IMAGE_SUFFIXES, normalize_array_to_uint8


@dataclass(slots=True, frozen=True)
class _FallbackClassificationResult:
    label: str
    is_positive: bool | None
    confidence: float
    summary: str = ""


@runtime_checkable
class _MedicalImageLike(Protocol):
    path: str
    file_name: str
    suffix: str
    kind: object
    size: object | None
    raw_bytes: bytes
    pixel_matrix: object | None
    metadata: object
    warnings: tuple[str, ...]


class MedicalImageClassifier:
    def __init__(
        self,
        config: DualBranchPredictConfig | None = None,
        classification_result_factory: Callable[..., object] | None = None,
    ) -> None:
        self.predictor = DualBranchPredictor(config)
        self.classification_result_factory = classification_result_factory or _FallbackClassificationResult

    @property
    def device(self):
        return self.predictor.device

    def classify(self, medical_image: object) -> object:
        payload = self.predict_payload(medical_image)
        return self._payload_to_result(payload)

    def predict_payload(self, medical_image: object) -> dict[str, object]:
        source_path = str(getattr(medical_image, "path", "") or "").strip()
        pixel_matrix = getattr(medical_image, "pixel_matrix", None)
        raw_bytes = bytes(getattr(medical_image, "raw_bytes", b""))
        image_path_hint = source_path or str(getattr(medical_image, "file_name", "") or "").strip() or None

        # Для ядра LMMed предпочтительнее работать с уже декодированным MedicalImage:
        # это снимает зависимость от существующего файла на диске и позволяет
        # классификатору работать даже без pydicom, если пиксельная матрица уже есть.
        if pixel_matrix is not None or raw_bytes:
            original_image = self._load_image_from_medical_image(medical_image)
            return self.predictor.predict_image(original_image, image_path=image_path_hint)

        if source_path and Path(source_path).exists():
            return self.predictor.predict(source_path)

        original_image = self._load_image_from_medical_image(medical_image)
        return self.predictor.predict_image(original_image, image_path=image_path_hint)

    def _payload_to_result(self, payload: dict[str, object]) -> object:
        raw_label = str(payload["predicted_label_name"])
        probability_pathology = float(payload["probability_pathology"])
        threshold = float(payload["threshold"])
        is_positive = raw_label == "pathology"
        confidence = probability_pathology if is_positive else (1.0 - probability_pathology)
        label = self._translate_label(raw_label)
        box_source = self._translate_box_source(str(payload.get("box_source", "")))
        summary = (
            f"Классификация: {label}. "
            f"Уверенность модели: {confidence:.1%}. "
            f"Вероятность дисплазии: {probability_pathology:.1%}. "
            f"Порог решения: {threshold:.1%}. "
            f"Источник локализации суставов: {box_source}."
        )
        return self.classification_result_factory(
            label=label,
            is_positive=is_positive,
            confidence=confidence,
            summary=summary,
        )

    @staticmethod
    def _translate_label(label: str) -> str:
        normalized = label.strip().lower()
        return {
            "normal": "Норма",
            "pathology": "Признаки дисплазии ТБС",
        }.get(normalized, label)

    @staticmethod
    def _translate_box_source(box_source: str) -> str:
        normalized = box_source.strip().lower()
        if normalized == "joint_boxes_csv":
            return "таблица областей суставов"
        if normalized == "localizer":
            return "локализатор суставов"
        if normalized.startswith("heuristic_fallback:"):
            profile = normalized.split(":", 1)[1] or "default"
            return f"эвристический профиль ({profile})"
        if not normalized:
            return "не указан"
        return box_source

    def _load_image_from_medical_image(self, medical_image: object) -> Image.Image:
        pixel_matrix = getattr(medical_image, "pixel_matrix", None)
        if pixel_matrix is not None:
            return self._image_from_pixel_matrix(pixel_matrix)

        raw_bytes = bytes(getattr(medical_image, "raw_bytes", b""))
        if raw_bytes:
            return self._image_from_raw_bytes(
                raw_bytes,
                suffix=str(getattr(medical_image, "suffix", "") or ""),
                kind=getattr(medical_image, "kind", None),
            )

        source_path = str(getattr(medical_image, "path", "") or "").strip()
        raise RuntimeError(
            "MedicalImage does not contain usable image data. "
            f"Expected an existing path, pixel_matrix, or raw_bytes. path={source_path!r}"
        )

    def _image_from_pixel_matrix(self, pixel_matrix: object) -> Image.Image:
        array = self._coerce_array(pixel_matrix)
        normalized = normalize_array_to_uint8(array)
        return Image.fromarray(normalized, mode="L")

    def _image_from_raw_bytes(self, raw_bytes: bytes, *, suffix: str, kind: object) -> Image.Image:
        suffix = str(suffix or "").lower()
        kind_text = str(kind).lower()
        prefer_dicom = suffix not in IMAGE_SUFFIXES or "dicom" in kind_text
        loaders = (
            (self._image_from_dicom_bytes, self._image_from_standard_image_bytes)
            if prefer_dicom
            else (self._image_from_standard_image_bytes, self._image_from_dicom_bytes)
        )

        errors: list[str] = []
        for loader in loaders:
            try:
                return loader(raw_bytes)
            except Exception as exc:
                errors.append(f"{loader.__name__}: {exc}")
        raise RuntimeError("Failed to decode MedicalImage.raw_bytes. " + " | ".join(errors))

    @staticmethod
    def _image_from_standard_image_bytes(raw_bytes: bytes) -> Image.Image:
        image = Image.open(BytesIO(raw_bytes)).convert("L")
        return ImageOps.exif_transpose(image)

    @staticmethod
    def _image_from_dicom_bytes(raw_bytes: bytes) -> Image.Image:
        if pydicom is None or apply_voi_lut is None:
            raise RuntimeError("Для декодирования DICOM-байтов классификатору требуется pydicom")
        dataset = pydicom.dcmread(BytesIO(raw_bytes), force=True)
        array = apply_voi_lut(dataset.pixel_array, dataset)
        if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
            array = np.max(array) - array
        normalized = normalize_array_to_uint8(array)
        return Image.fromarray(normalized, mode="L")

    @staticmethod
    def _coerce_array(pixel_matrix: object) -> np.ndarray:
        size = getattr(pixel_matrix, "size", None)
        raw_values = getattr(pixel_matrix, "values", None)
        channels = max(1, int(getattr(pixel_matrix, "channels", 1) or 1))
        if size is not None and isinstance(raw_values, (bytes, bytearray, memoryview)):
            width = int(getattr(size, "width", 0) or 0)
            height = int(getattr(size, "height", 0) or 0)
            if width > 0 and height > 0:
                dtype = MedicalImageClassifier._numpy_dtype(str(getattr(pixel_matrix, "data_type", "uint8") or "uint8"))
                values = np.frombuffer(raw_values, dtype=dtype)
                expected = width * height * channels
                if values.size >= expected:
                    values = values[:expected]
                    if channels == 1:
                        return values.reshape((height, width))
                    array = values.reshape((height, width, channels)).astype(np.float32, copy=False)
                    if channels == 2:
                        return array[..., 0]
                    rgb = array[..., :3]
                    return np.tensordot(
                        rgb,
                        np.array([0.299, 0.587, 0.114], dtype=np.float32),
                        axes=([-1], [0]),
                    )

        candidates: list[object] = []
        for attr_name in ("array", "data", "pixels", "matrix", "values", "numpy"):
            if not hasattr(pixel_matrix, attr_name):
                continue
            candidate = getattr(pixel_matrix, attr_name)
            if callable(candidate):
                try:
                    candidate = candidate()
                except TypeError:
                    continue
            if isinstance(candidate, (bytes, bytearray, memoryview, str)):
                continue
            candidates.append(candidate)
        candidates.append(pixel_matrix)

        last_error: Exception | None = None
        for candidate in candidates:
            try:
                array = np.asarray(candidate)
            except Exception as exc:
                last_error = exc
                continue
            if array.size == 0:
                continue
            return array

        raise TypeError("Unable to convert MedicalImage.pixel_matrix to a numpy array.") from last_error

    @staticmethod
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


def classify_medical_image(
    medical_image: object,
    config: DualBranchPredictConfig | None = None,
    classification_result_factory: Callable[..., object] | None = None,
) -> object:
    classifier = MedicalImageClassifier(
        config=config,
        classification_result_factory=classification_result_factory,
    )
    return classifier.classify(medical_image)

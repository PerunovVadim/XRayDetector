"""Вспомогательные функции преобразования для быстрого показа в просмотрщике"""

from __future__ import annotations

import numpy as np
from PIL import Image

from lmmed.core.models import MedicalImage, PixelMatrix


def medical_image_to_display_array(image: MedicalImage) -> np.ndarray:
    if image.pixel_matrix is None:
        raise ValueError("Медицинское изображение не содержит пиксельную матрицу.")

    if image.kind.value == "dicom":
        return _dicom_to_uint8(image)
    return _raster_to_uint8(image)


def transform_display_array(array: np.ndarray, quarter_turns: int, mirror_horizontal: bool) -> np.ndarray:
    transformed = array
    turns = quarter_turns % 4
    if turns:
        transformed = np.rot90(transformed, -turns)
    if mirror_horizontal:
        transformed = np.fliplr(transformed)
    return np.ascontiguousarray(transformed)


def adjust_display_array(base_array: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    if abs(brightness) < 0.01 and abs(contrast) < 0.01:
        return base_array

    working = base_array.astype(np.float32, copy=False)
    alpha_channel: np.ndarray | None = None
    if working.ndim == 3 and working.shape[2] == 4:
        alpha_channel = working[..., 3:4].copy()
        working = working[..., :3]

    contrast_factor = max(0.05, 1.0 + (contrast / 100.0))
    brightness_shift = (brightness / 100.0) * 255.0
    adjusted = np.clip((working - 127.5) * contrast_factor + 127.5 + brightness_shift, 0, 255).astype(np.uint8)

    if alpha_channel is not None:
        adjusted = np.concatenate((adjusted, alpha_channel.astype(np.uint8)), axis=2)

    return np.ascontiguousarray(adjusted)


def _raster_to_uint8(image: MedicalImage) -> np.ndarray:
    pixel_matrix = image.pixel_matrix
    if pixel_matrix is None:
        raise ValueError("Растровое изображение не содержит пиксельную матрицу.")

    raster_metadata = image.metadata.raster
    color_mode = raster_metadata.color_mode if raster_metadata is not None else ""
    width = pixel_matrix.size.width
    height = pixel_matrix.size.height

    if color_mode in {"RGB", "RGBA", "LA", "CMYK"} or pixel_matrix.channels in {2, 3, 4}:
        pil_mode = color_mode or _pil_mode_from_channels(pixel_matrix.channels)
        pil_image = Image.frombytes(pil_mode, (width, height), pixel_matrix.values)
        if pil_image.mode in {"LA", "CMYK"}:
            pil_image = pil_image.convert("RGBA")
        array = np.asarray(pil_image)
        return np.ascontiguousarray(array.astype(np.uint8, copy=False))

    scalar = _reshape_scalar_matrix(pixel_matrix)
    normalized = _normalize_scalar_to_uint8(scalar)
    return np.ascontiguousarray(normalized)


def _dicom_to_uint8(image: MedicalImage) -> np.ndarray:
    pixel_matrix = image.pixel_matrix
    dicom = image.metadata.dicom
    if pixel_matrix is None or dicom is None:
        raise ValueError("В DICOM-изображении отсутствуют метаданные, необходимые для отображения.")

    array = _reshape_scalar_matrix(pixel_matrix)
    bits_allocated = dicom.bits_allocated or (np.dtype(array.dtype).itemsize * 8)
    bits_stored = dicom.bits_stored or bits_allocated

    if bits_stored < bits_allocated:
        mask = (1 << bits_stored) - 1
        array = array.astype(np.int32, copy=False) & mask
        if dicom.pixel_representation:
            sign_bit = 1 << (bits_stored - 1)
            signed_range = 1 << bits_stored
            array = np.where(array & sign_bit, array - signed_range, array)

    float_array = array.astype(np.float32, copy=False)
    if dicom.rescale_slope not in (None, 1.0):
        float_array *= float(dicom.rescale_slope)
    if dicom.rescale_intercept not in (None, 0.0):
        float_array += float(dicom.rescale_intercept)

    if dicom.window_center is not None and dicom.window_width not in (None, 0.0, 1.0):
        low = float(dicom.window_center) - 0.5 - (float(dicom.window_width) - 1.0) / 2.0
        high = float(dicom.window_center) - 0.5 + (float(dicom.window_width) - 1.0) / 2.0
    else:
        low = float(np.min(float_array))
        high = float(np.max(float_array))
        if np.isclose(low, high):
            high = low + 1.0

    normalized = np.clip((float_array - low) * 255.0 / max(high - low, 1e-6), 0, 255).astype(np.uint8)
    if dicom.photometric_interpretation.upper() == "MONOCHROME1":
        normalized = 255 - normalized
    return np.ascontiguousarray(normalized)


def _reshape_scalar_matrix(pixel_matrix: PixelMatrix) -> np.ndarray:
    dtype = _numpy_dtype(pixel_matrix.data_type)
    values = np.frombuffer(pixel_matrix.values, dtype=dtype)
    expected = pixel_matrix.size.width * pixel_matrix.size.height
    if values.size < expected:
        raise ValueError("Данные пиксельной матрицы неполные.")
    return values[:expected].reshape(pixel_matrix.size.height, pixel_matrix.size.width)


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


def _normalize_scalar_to_uint8(array: np.ndarray) -> np.ndarray:
    working = array.astype(np.float32, copy=False)
    low = float(np.min(working))
    high = float(np.max(working))
    if np.isclose(low, high):
        high = low + 1.0
    return np.clip((working - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def _pil_mode_from_channels(channels: int) -> str:
    return {
        1: "L",
        2: "LA",
        3: "RGB",
        4: "RGBA",
    }.get(channels, "RGBA")

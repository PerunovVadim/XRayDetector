"""Вспомогательные функции загрузки изображений для предпросмотра и типизированного анализа"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from lmmed.core.models import (
    DicomImageMetadata,
    ImageKind,
    ImageMetadata,
    ImageOrientation,
    ImageSize,
    MedicalImage,
    PixelMatrix,
    PixelSpacing,
    RasterImageMetadata,
)

UPLOAD_FILE_EXTENSIONS = ["png", "jpg", "jpeg", "bmp", "dcm", "dicom"]
_DICOM_SUFFIXES = {".dcm", ".dicom"}
_PREVIEW_MAX_EDGE = 1600
_EXPLICIT_VR_LONG_LENGTH = {b"OB", b"OD", b"OF", b"OL", b"OW", b"SQ", b"UC", b"UR", b"UT", b"UN"}
_SUPPORTED_TRANSFER_SYNTAXES = {
    "1.2.840.10008.1.2": False,
    "1.2.840.10008.1.2.1": True,
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8"
_BMP_SIGNATURE = b"BM"
_EXIF_ORIENTATION_TAG = 274
_DICOM_MONOCHROME_INTERPRETATIONS = {"MONOCHROME1", "MONOCHROME2"}
_TAG_TRANSFER_SYNTAX_UID = (0x0002, 0x0010)
_TAG_SAMPLES_PER_PIXEL = (0x0028, 0x0002)
_TAG_PHOTOMETRIC_INTERPRETATION = (0x0028, 0x0004)
_TAG_ROWS = (0x0028, 0x0010)
_TAG_COLUMNS = (0x0028, 0x0011)
_TAG_PIXEL_SPACING = (0x0028, 0x0030)
_TAG_WINDOW_CENTER = (0x0028, 0x1050)
_TAG_WINDOW_WIDTH = (0x0028, 0x1051)
_TAG_RESCALE_INTERCEPT = (0x0028, 0x1052)
_TAG_RESCALE_SLOPE = (0x0028, 0x1053)
_TAG_BITS_ALLOCATED = (0x0028, 0x0100)
_TAG_BITS_STORED = (0x0028, 0x0101)
_TAG_PIXEL_REPRESENTATION = (0x0028, 0x0103)
_TAG_PIXEL_DATA = (0x7FE0, 0x0010)
_TAG_MODALITY = (0x0008, 0x0060)
_TAG_PATIENT_ID = (0x0010, 0x0020)
_TAG_STUDY_DESCRIPTION = (0x0008, 0x1030)
_TAG_IMAGER_PIXEL_SPACING = (0x0018, 0x1164)
_TAG_VIEW_POSITION = (0x0018, 0x5101)
_TAG_PATIENT_ORIENTATION = (0x0020, 0x0020)


class DicomPreviewError(ValueError):
    """Выбрасывается, когда DICOM-файл не удаётся разобрать или визуализировать."""


@dataclass(slots=True, frozen=True)
class PreviewImage:
    source_bytes: bytes
    size: ImageSize | None
    preview_size: ImageSize | None
    mime_type: str
    kind: ImageKind


@dataclass(slots=True)
class _DicomImage:
    rows: int
    columns: int
    samples_per_pixel: int
    photometric_interpretation: str
    bits_allocated: int
    bits_stored: int
    pixel_representation: int
    rescale_slope: float
    rescale_intercept: float
    window_center: float | None
    window_width: float | None
    pixel_data: bytes
    transfer_syntax_uid: str = "1.2.840.10008.1.2"
    modality: str = "Unknown"
    patient_id: str = "Unknown"
    study_description: str = ""
    pixel_spacing: tuple[float, float] | None = None
    imager_pixel_spacing: tuple[float, float] | None = None
    view_position: str = ""
    patient_orientation: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class _RasterPayload:
    size: ImageSize
    pixel_matrix: PixelMatrix
    metadata: ImageMetadata
    warnings: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class _RasterModeSpec:
    data_type: str
    bit_depth: int
    color_space: str


_DEFAULT_RASTER_MODE_SPEC = _RasterModeSpec(data_type="uint8", bit_depth=8, color_space="unknown")
_RASTER_MODE_SPECS = {
    "L": _RasterModeSpec(data_type="uint8", bit_depth=8, color_space="grayscale"),
    "LA": _RasterModeSpec(data_type="uint8", bit_depth=8, color_space="grayscale-alpha"),
    "RGB": _RasterModeSpec(data_type="uint8", bit_depth=8, color_space="rgb"),
    "RGBA": _RasterModeSpec(data_type="uint8", bit_depth=8, color_space="rgba"),
    "CMYK": _RasterModeSpec(data_type="uint8", bit_depth=8, color_space="cmyk"),
    "I;16": _RasterModeSpec(data_type="uint16", bit_depth=16, color_space="grayscale"),
    "I;16L": _RasterModeSpec(data_type="uint16_le", bit_depth=16, color_space="grayscale"),
    "I;16B": _RasterModeSpec(data_type="uint16_be", bit_depth=16, color_space="grayscale"),
    "I": _RasterModeSpec(data_type="int32", bit_depth=32, color_space="scalar"),
    "F": _RasterModeSpec(data_type="float32", bit_depth=32, color_space="scalar"),
}
_PASSTHROUGH_RASTER_MODES = frozenset(_RASTER_MODE_SPECS)
_RASTER_MODE_CONVERSIONS = {
    "1": ("L", "1-битное растровое изображение преобразовано в 8-битный градационный формат."),
    "P": ("RGB", "Палитровое растровое изображение преобразовано в RGB."),
    "PA": ("RGBA", "Палитровое растровое изображение с альфа-каналом преобразовано в RGBA."),
    "HSV": ("RGB", "Растровый режим 'HSV' преобразован в RGB."),
    "YCbCr": ("RGB", "Растровый режим 'YCbCr' преобразован в RGB."),
    "LAB": ("RGB", "Растровый режим 'LAB' преобразован в RGB."),
}


def load_preview_image(file_path: Path) -> PreviewImage:
    """Подготавливает изображение для лёгкого показа в настольном интерфейсе."""

    raw_bytes = file_path.read_bytes()
    suffix = file_path.suffix.lower()
    dicom_image = _resolve_dicom_candidate(raw_bytes, suffix)
    if dicom_image is not None:
        preview_pixels = _render_grayscale_pixels(dicom_image)
        preview_width, preview_height, preview_pixels = _downscale_grayscale_pixels(
            dicom_image.columns,
            dicom_image.rows,
            preview_pixels,
            max_edge=_PREVIEW_MAX_EDGE,
        )
        preview_bytes = _build_grayscale_bmp(preview_width, preview_height, preview_pixels)
        return PreviewImage(
            source_bytes=preview_bytes,
            size=ImageSize(width=dicom_image.columns, height=dicom_image.rows),
            preview_size=ImageSize(width=preview_width, height=preview_height),
            mime_type="image/bmp",
            kind=ImageKind.DICOM,
        )

    raster_size = _parse_raster_size(raw_bytes, suffix) or _probe_raster_size(raw_bytes)
    return PreviewImage(
        source_bytes=raw_bytes,
        size=raster_size,
        preview_size=raster_size,
        mime_type=_guess_mime_type(suffix),
        kind=ImageKind.RASTER,
    )


def load_medical_image(path: str) -> MedicalImage:
    """Загружает медицинское изображение в единый контракт анализа."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    raw_bytes = file_path.read_bytes()
    return _build_medical_image(
        raw_bytes,
        path=str(file_path),
        file_name=file_path.name,
        suffix=file_path.suffix.lower(),
    )


def load_medical_image_from_bytes(
    raw_bytes: bytes,
    file_name: str = "upload",
    *,
    path: str | None = None,
) -> MedicalImage:
    """Загружает медицинское изображение из байтов в памяти для API-сценариев."""

    if not raw_bytes:
        raise ValueError("Пустое содержимое изображения.")

    normalized_name = Path(file_name or "upload").name or "upload"
    suffix = Path(normalized_name).suffix.lower()
    return _build_medical_image(
        raw_bytes,
        path=path or normalized_name,
        file_name=normalized_name,
        suffix=suffix,
    )


def _build_medical_image(
    raw_bytes: bytes,
    *,
    path: str,
    file_name: str,
    suffix: str,
) -> MedicalImage:
    dicom_image = _resolve_dicom_candidate(raw_bytes, suffix)
    if dicom_image is not None:
        return _build_dicom_medical_image(
            raw_bytes=raw_bytes,
            path=path,
            file_name=file_name,
            suffix=suffix,
            dicom_image=dicom_image,
        )

    raster_payload = _load_raster_image(raw_bytes, suffix)
    return MedicalImage(
        path=path,
        file_name=file_name,
        suffix=suffix,
        kind=ImageKind.RASTER,
        size=raster_payload.size,
        raw_bytes=raw_bytes,
        pixel_matrix=raster_payload.pixel_matrix,
        metadata=raster_payload.metadata,
        warnings=raster_payload.warnings,
    )


def _build_dicom_medical_image(
    *,
    raw_bytes: bytes,
    path: str,
    file_name: str,
    suffix: str,
    dicom_image: _DicomImage,
) -> MedicalImage:
    size = ImageSize(width=dicom_image.columns, height=dicom_image.rows)
    pixel_spacing = _resolve_dicom_pixel_spacing(dicom_image)
    warnings: tuple[str, ...] = ()
    if not pixel_spacing.is_defined:
        warnings = ("В метаданных DICOM отсутствует шаг пикселя.",)

    return MedicalImage(
        path=path,
        file_name=file_name,
        suffix=suffix,
        kind=ImageKind.DICOM,
        size=size,
        raw_bytes=raw_bytes,
        pixel_matrix=_build_dicom_pixel_matrix(dicom_image),
        metadata=ImageMetadata(
            mime_type="application/dicom",
            bit_depth=dicom_image.bits_stored,
            pixel_spacing=pixel_spacing,
            orientation=ImageOrientation(
                view_position=dicom_image.view_position,
                patient_orientation=dicom_image.patient_orientation,
            ),
            dicom=DicomImageMetadata(
                modality=dicom_image.modality,
                patient_id=dicom_image.patient_id,
                study_description=dicom_image.study_description,
                transfer_syntax_uid=dicom_image.transfer_syntax_uid,
                photometric_interpretation=dicom_image.photometric_interpretation,
                samples_per_pixel=dicom_image.samples_per_pixel,
                bits_allocated=dicom_image.bits_allocated,
                bits_stored=dicom_image.bits_stored,
                pixel_representation=dicom_image.pixel_representation,
                window_center=dicom_image.window_center,
                window_width=dicom_image.window_width,
                rescale_slope=dicom_image.rescale_slope,
                rescale_intercept=dicom_image.rescale_intercept,
            ),
        ),
        warnings=warnings,
    )


def _resolve_dicom_candidate(raw_bytes: bytes, suffix: str) -> _DicomImage | None:
    if suffix in _DICOM_SUFFIXES:
        return _parse_dicom_image(raw_bytes)

    if suffix:
        return None

    try:
        return _parse_dicom_image(raw_bytes)
    except DicomPreviewError:
        return None


def _load_raster_image(raw_bytes: bytes, suffix: str) -> _RasterPayload:
    try:
        with Image.open(BytesIO(raw_bytes)) as image:
            image.load()
            pixel_image, warnings = _normalize_raster_mode(image)
            return _build_raster_payload(
                image=image,
                pixel_image=pixel_image,
                warnings=warnings,
                suffix=suffix,
            )
    except UnidentifiedImageError as error:
        raise ValueError(f"Неподдерживаемый растровый формат: {suffix or 'неизвестный'}") from error


def _build_raster_payload(
    *,
    image: Image.Image,
    pixel_image: Image.Image,
    warnings: list[str],
    suffix: str,
) -> _RasterPayload:
    band_names = tuple(str(band).lower() for band in pixel_image.getbands())
    image_size = ImageSize(width=pixel_image.width, height=pixel_image.height)
    dpi = _extract_dpi(image)
    mime_type = Image.MIME.get(image.format or "", _guess_mime_type(suffix))
    mode_spec = _RASTER_MODE_SPECS.get(pixel_image.mode, _DEFAULT_RASTER_MODE_SPEC)

    return _RasterPayload(
        size=image_size,
        pixel_matrix=PixelMatrix(
            size=image_size,
            channels=len(band_names) or 1,
            data_type=mode_spec.data_type,
            bit_depth=mode_spec.bit_depth,
            color_space=mode_spec.color_space,
            channel_names=band_names,
            normalized=False,
            values=pixel_image.tobytes(),
        ),
        metadata=ImageMetadata(
            mime_type=mime_type,
            bit_depth=mode_spec.bit_depth,
            pixel_spacing=_pixel_spacing_from_dpi(dpi),
            orientation=_extract_raster_orientation(image),
            raster=RasterImageMetadata(
                format_name=image.format or suffix.lstrip(".").upper() or "UNKNOWN",
                mime_type=mime_type,
                color_mode=pixel_image.mode,
                channel_names=band_names,
                dpi=dpi,
            ),
        ),
        warnings=tuple(warnings),
    )


def _normalize_raster_mode(image: Image.Image) -> tuple[Image.Image, list[str]]:
    mode = image.mode
    warnings: list[str] = []

    if mode in _PASSTHROUGH_RASTER_MODES:
        return image, warnings

    conversion = _RASTER_MODE_CONVERSIONS.get(mode)
    if conversion is not None:
        target_mode, message = conversion
        warnings.append(message)
        return image.convert(target_mode), warnings

    warnings.append(f"Растровый режим '{mode}' преобразован в RGBA.")
    return image.convert("RGBA"), warnings


def _extract_dpi(image: Image.Image) -> tuple[float, float] | None:
    raw_dpi = image.info.get("dpi")
    if not isinstance(raw_dpi, (tuple, list)) or len(raw_dpi) < 2:
        return None
    dpi = float(raw_dpi[0]), float(raw_dpi[1])
    return dpi if min(dpi) > 0 else None


def _pixel_spacing_from_dpi(dpi: tuple[float, float] | None) -> PixelSpacing:
    if dpi is None:
        return PixelSpacing()
    return PixelSpacing(row=25.4 / dpi[1], column=25.4 / dpi[0], source="dpi")


def _extract_raster_orientation(image: Image.Image) -> ImageOrientation:
    exif_orientation: int | None = None
    try:
        exif = image.getexif()
    except (AttributeError, ValueError, TypeError):
        exif = None

    if exif is not None:
        raw_orientation = exif.get(_EXIF_ORIENTATION_TAG)
        if raw_orientation is not None:
            try:
                exif_orientation = int(raw_orientation)
            except (TypeError, ValueError):
                exif_orientation = None

    rotation, flip_horizontal, flip_vertical = _orientation_transform(exif_orientation)
    return ImageOrientation(
        rotation_degrees=rotation,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
        exif_orientation=exif_orientation,
    )


def _orientation_transform(exif_orientation: int | None) -> tuple[int, bool, bool]:
    return {
        None: (0, False, False),
        1: (0, False, False),
        2: (0, True, False),
        3: (180, False, False),
        4: (0, False, True),
        5: (270, True, False),
        6: (90, False, False),
        7: (90, True, False),
        8: (270, False, False),
    }.get(exif_orientation, (0, False, False))


def _resolve_dicom_pixel_spacing(dicom_image: _DicomImage) -> PixelSpacing:
    for source, spacing in (
        ("pixel_spacing", dicom_image.pixel_spacing),
        ("imager_pixel_spacing", dicom_image.imager_pixel_spacing),
    ):
        if spacing is not None:
            row, column = spacing
            return PixelSpacing(row=row, column=column, source=source)
    return PixelSpacing()


def _build_dicom_pixel_matrix(dicom_image: _DicomImage) -> PixelMatrix:
    frame = _dicom_frame_bytes(dicom_image)
    return PixelMatrix(
        size=ImageSize(width=dicom_image.columns, height=dicom_image.rows),
        channels=1,
        data_type=_dicom_data_type(dicom_image.bits_allocated, dicom_image.pixel_representation),
        bit_depth=dicom_image.bits_stored,
        color_space="grayscale",
        channel_names=("gray",),
        normalized=False,
        values=frame,
    )


def _dicom_data_type(bits_allocated: int, pixel_representation: int) -> str:
    if bits_allocated == 8:
        return "int8" if pixel_representation else "uint8"
    if bits_allocated == 16:
        return "int16" if pixel_representation else "uint16"
    return "bytes"


def _guess_mime_type(suffix: str) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
        ".dcm": "application/dicom",
        ".dicom": "application/dicom",
    }.get(suffix, "application/octet-stream")


def _probe_raster_size(raw_bytes: bytes) -> ImageSize | None:
    try:
        with Image.open(BytesIO(raw_bytes)) as image:
            return ImageSize(width=image.width, height=image.height)
    except (UnidentifiedImageError, OSError):
        return None


def _parse_raster_size(raw_bytes: bytes, suffix: str) -> ImageSize | None:
    for suffixes, signature, parser in (
        ({".png"}, _PNG_SIGNATURE, _parse_png_size),
        ({".jpg", ".jpeg"}, _JPEG_SIGNATURE, _parse_jpeg_size),
        ({".bmp"}, _BMP_SIGNATURE, _parse_bmp_size),
    ):
        if suffix in suffixes or raw_bytes.startswith(signature):
            return parser(raw_bytes)
    return None


def _parse_png_size(raw_bytes: bytes) -> ImageSize | None:
    if len(raw_bytes) < 24 or not raw_bytes.startswith(_PNG_SIGNATURE):
        return None
    width, height = struct.unpack(">II", raw_bytes[16:24])
    if width <= 0 or height <= 0:
        return None
    return ImageSize(width=width, height=height)


def _parse_bmp_size(raw_bytes: bytes) -> ImageSize | None:
    if len(raw_bytes) < 26 or not raw_bytes.startswith(_BMP_SIGNATURE):
        return None
    width, height = struct.unpack_from("<ii", raw_bytes, 18)
    if width == 0 or height == 0:
        return None
    return ImageSize(width=abs(width), height=abs(height))


def _parse_jpeg_size(raw_bytes: bytes) -> ImageSize | None:
    if len(raw_bytes) < 4 or not raw_bytes.startswith(_JPEG_SIGNATURE):
        return None

    index = 2
    while index + 1 < len(raw_bytes):
        if raw_bytes[index] != 0xFF:
            index += 1
            continue

        while index < len(raw_bytes) and raw_bytes[index] == 0xFF:
            index += 1

        if index >= len(raw_bytes):
            break

        marker = raw_bytes[index]
        index += 1

        if marker in {0xD8, 0xD9}:
            continue
        if marker == 0xDA:
            break
        if index + 2 > len(raw_bytes):
            break

        segment_length = struct.unpack(">H", raw_bytes[index : index + 2])[0]
        if segment_length < 2 or index + segment_length > len(raw_bytes):
            break

        if marker in {
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        }:
            if index + 7 > len(raw_bytes):
                break
            height, width = struct.unpack(">HH", raw_bytes[index + 3 : index + 7])
            if width <= 0 or height <= 0:
                return None
            return ImageSize(width=width, height=height)

        index += segment_length

    return None


def _parse_dicom_image(raw_bytes: bytes) -> _DicomImage:
    if len(raw_bytes) < 8:
        raise DicomPreviewError("DICOM-файл слишком короткий.")

    if len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM":
        dataset_start, explicit_vr, transfer_syntax_uid = _parse_file_meta(raw_bytes)
        return _read_dataset(raw_bytes, dataset_start, explicit_vr, transfer_syntax_uid=transfer_syntax_uid)

    parse_errors: list[str] = []
    for explicit_vr, transfer_syntax_uid in (
        (True, "1.2.840.10008.1.2.1"),
        (False, "1.2.840.10008.1.2"),
    ):
        try:
            return _read_dataset(raw_bytes, 0, explicit_vr, transfer_syntax_uid=transfer_syntax_uid)
        except DicomPreviewError as error:
            parse_errors.append(str(error))

    raise DicomPreviewError(parse_errors[-1] if parse_errors else "Не удалось разобрать структуру DICOM.")


def _parse_file_meta(raw_bytes: bytes) -> tuple[int, bool, str]:
    position = 132
    transfer_syntax_uid = "1.2.840.10008.1.2"

    while position + 8 <= len(raw_bytes):
        group, _ = struct.unpack_from("<HH", raw_bytes, position)
        if group != 0x0002:
            break

        tag, value, position = _read_data_element(raw_bytes, position, explicit_vr=True)
        if tag == _TAG_TRANSFER_SYNTAX_UID:
            transfer_syntax_uid = _decode_text(value)

    if transfer_syntax_uid not in _SUPPORTED_TRANSFER_SYNTAXES:
        raise DicomPreviewError("Поддерживаются только несжатые little-endian синтаксисы передачи DICOM.")

    return position, _SUPPORTED_TRANSFER_SYNTAXES[transfer_syntax_uid], transfer_syntax_uid


def _read_dataset(
    raw_bytes: bytes,
    start: int,
    explicit_vr: bool,
    *,
    transfer_syntax_uid: str,
) -> _DicomImage:
    elements: dict[tuple[int, int], bytes] = {}
    position = start

    while position + 8 <= len(raw_bytes):
        tag, value, position = _read_data_element(raw_bytes, position, explicit_vr=explicit_vr)
        elements[tag] = value
        if tag == _TAG_PIXEL_DATA:
            break

    if _TAG_PIXEL_DATA not in elements:
        raise DicomPreviewError("В DICOM-файле отсутствует поле Pixel Data.")

    rows = _parse_int(elements.get(_TAG_ROWS), "число строк")
    columns = _parse_int(elements.get(_TAG_COLUMNS), "число столбцов")
    samples_per_pixel = _parse_int(elements.get(_TAG_SAMPLES_PER_PIXEL), "число сэмплов на пиксель", default=1)
    photometric_interpretation = _decode_text(
        elements.get(_TAG_PHOTOMETRIC_INTERPRETATION, b"MONOCHROME2")
    ).upper()
    bits_allocated = _parse_int(elements.get(_TAG_BITS_ALLOCATED), "выделенные биты")
    bits_stored = _parse_int(elements.get(_TAG_BITS_STORED), "сохранённые биты", default=bits_allocated)
    pixel_representation = _parse_int(
        elements.get(_TAG_PIXEL_REPRESENTATION),
        "представление пикселя",
        default=0,
    )

    if rows <= 0 or columns <= 0:
        raise DicomPreviewError("Некорректный размер DICOM-изображения.")
    if samples_per_pixel != 1:
        raise DicomPreviewError("Сейчас поддерживаются только монохромные DICOM-изображения.")
    if photometric_interpretation not in _DICOM_MONOCHROME_INTERPRETATIONS:
        raise DicomPreviewError("Поддерживаются только DICOM-изображения MONOCHROME1 и MONOCHROME2.")
    if bits_allocated not in {8, 16}:
        raise DicomPreviewError("Поддерживаются только 8-битные и 16-битные DICOM-изображения.")
    if bits_stored <= 0 or bits_stored > bits_allocated:
        raise DicomPreviewError("Некорректное значение поля Bits Stored.")

    return _DicomImage(
        rows=rows,
        columns=columns,
        samples_per_pixel=samples_per_pixel,
        photometric_interpretation=photometric_interpretation,
        bits_allocated=bits_allocated,
        bits_stored=bits_stored,
        pixel_representation=pixel_representation,
        rescale_slope=_parse_float(elements.get(_TAG_RESCALE_SLOPE), default=1.0) or 1.0,
        rescale_intercept=_parse_float(elements.get(_TAG_RESCALE_INTERCEPT), default=0.0) or 0.0,
        window_center=_parse_float(elements.get(_TAG_WINDOW_CENTER)),
        window_width=_parse_float(elements.get(_TAG_WINDOW_WIDTH)),
        pixel_data=elements[_TAG_PIXEL_DATA],
        transfer_syntax_uid=transfer_syntax_uid,
        modality=_decode_text(elements.get(_TAG_MODALITY, b"Unknown")) or "Unknown",
        patient_id=_decode_text(elements.get(_TAG_PATIENT_ID, b"Unknown")) or "Unknown",
        study_description=_decode_text(elements.get(_TAG_STUDY_DESCRIPTION, b"")),
        pixel_spacing=_parse_float_pair(elements.get(_TAG_PIXEL_SPACING)),
        imager_pixel_spacing=_parse_float_pair(elements.get(_TAG_IMAGER_PIXEL_SPACING)),
        view_position=_decode_text(elements.get(_TAG_VIEW_POSITION, b"")),
        patient_orientation=_parse_multi_text(elements.get(_TAG_PATIENT_ORIENTATION)),
    )


def _read_data_element(raw_bytes: bytes, position: int, *, explicit_vr: bool) -> tuple[tuple[int, int], bytes, int]:
    if position + 8 > len(raw_bytes):
        raise DicomPreviewError("Поток DICOM оборвался в середине заголовка элемента.")

    group, element = struct.unpack_from("<HH", raw_bytes, position)
    position += 4

    if explicit_vr:
        if position + 2 > len(raw_bytes):
            raise DicomPreviewError("Поток DICOM оборвался при чтении VR.")

        vr = raw_bytes[position : position + 2]
        position += 2
        if vr in _EXPLICIT_VR_LONG_LENGTH:
            if position + 2 > len(raw_bytes):
                raise DicomPreviewError("Поток DICOM оборвался при чтении зарезервированных байтов long-VR.")
            position += 2
            if position + 4 > len(raw_bytes):
                raise DicomPreviewError("Поток DICOM оборвался при чтении длины элемента.")
            value_length = struct.unpack_from("<I", raw_bytes, position)[0]
            position += 4
        else:
            if position + 2 > len(raw_bytes):
                raise DicomPreviewError("Поток DICOM оборвался при чтении длины элемента.")
            value_length = struct.unpack_from("<H", raw_bytes, position)[0]
            position += 2
    else:
        if position + 4 > len(raw_bytes):
            raise DicomPreviewError("Поток DICOM оборвался при чтении длины элемента.")
        value_length = struct.unpack_from("<I", raw_bytes, position)[0]
        position += 4

    if value_length == 0xFFFFFFFF:
        raise DicomPreviewError("Последовательности неопределённой длины и сжатый DICOM пока не поддерживаются.")

    value_end = position + value_length
    if value_end > len(raw_bytes):
        raise DicomPreviewError("DICOM содержит неполный или повреждённый элемент.")

    return (group, element), raw_bytes[position:value_end], value_end


def _parse_int(raw_value: bytes | None, field_name: str, *, default: int | None = None) -> int:
    if raw_value is None or len(raw_value) == 0:
        if default is not None:
            return default
        raise DicomPreviewError(f"В DICOM отсутствует поле '{field_name}'.")

    if len(raw_value) == 1:
        return raw_value[0]
    if len(raw_value) == 2:
        return struct.unpack("<H", raw_value)[0]
    if len(raw_value) == 4:
        return struct.unpack("<I", raw_value)[0]

    text_value = _decode_text(raw_value)
    if not text_value:
        if default is not None:
            return default
        raise DicomPreviewError(f"Поле DICOM '{field_name}' имеет некорректное значение.")

    try:
        return int(float(text_value.split("\\")[0]))
    except ValueError as error:
        raise DicomPreviewError(f"Поле DICOM '{field_name}' имеет некорректное значение.") from error


def _parse_float(raw_value: bytes | None, *, default: float | None = None) -> float | None:
    if raw_value is None or len(raw_value) == 0:
        return default

    text_value = _decode_text(raw_value)
    if not text_value:
        return default

    try:
        return float(text_value.split("\\")[0])
    except ValueError as error:
        raise DicomPreviewError("Не удалось разобрать числовое поле DICOM.") from error


def _parse_float_pair(raw_value: bytes | None) -> tuple[float, float] | None:
    if raw_value is None or len(raw_value) == 0:
        return None

    parts = [part for part in _decode_text(raw_value).split("\\") if part]
    if len(parts) < 2:
        return None

    try:
        return float(parts[0]), float(parts[1])
    except ValueError as error:
        raise DicomPreviewError("Не удалось разобрать шаг пикселя DICOM.") from error


def _parse_multi_text(raw_value: bytes | None) -> tuple[str, ...]:
    if raw_value is None or len(raw_value) == 0:
        return ()
    return tuple(part for part in _decode_text(raw_value).split("\\") if part)


def _decode_text(raw_value: bytes) -> str:
    return raw_value.decode("ascii", errors="ignore").strip(" \x00")


def _render_grayscale_pixels(dicom_image: _DicomImage) -> bytes:
    frame = _dicom_frame_bytes(dicom_image)
    low, high = _resolve_window(frame, dicom_image)
    pixels = bytearray(dicom_image.rows * dicom_image.columns)
    invert = dicom_image.photometric_interpretation == "MONOCHROME1"

    for index, value in enumerate(_iter_rescaled_samples(frame, dicom_image)):
        pixel = _scale_to_byte(value, low, high)
        pixels[index] = 255 - pixel if invert else pixel

    return bytes(pixels)


def _resolve_window(frame: bytes, dicom_image: _DicomImage) -> tuple[float, float]:
    if dicom_image.window_center is not None and dicom_image.window_width is not None and dicom_image.window_width > 1:
        low = dicom_image.window_center - 0.5 - (dicom_image.window_width - 1) / 2
        high = dicom_image.window_center - 0.5 + (dicom_image.window_width - 1) / 2
        return low, max(high, low + 1.0)

    min_value: float | None = None
    max_value: float | None = None
    for value in _iter_rescaled_samples(frame, dicom_image):
        if min_value is None or value < min_value:
            min_value = value
        if max_value is None or value > max_value:
            max_value = value

    if min_value is None or max_value is None:
        raise DicomPreviewError("Поле Pixel Data пустое.")
    if math.isclose(min_value, max_value):
        max_value = min_value + 1.0
    return min_value, max_value


def _iter_samples(frame: bytes, bits_allocated: int, bits_stored: int, pixel_representation: int):
    stored_bits = bits_stored or bits_allocated
    if bits_allocated == 8:
        mask = (1 << stored_bits) - 1 if stored_bits < 8 else 0xFF
        sign_bit = 1 << (stored_bits - 1)
        signed_range = 1 << stored_bits
        for raw_value in frame:
            sample = raw_value & mask
            if pixel_representation and sample & sign_bit:
                sample -= signed_range
            yield sample
        return

    mask = (1 << stored_bits) - 1 if stored_bits < 16 else 0xFFFF
    sign_bit = 1 << (stored_bits - 1)
    signed_range = 1 << stored_bits if stored_bits < 16 else 0x10000
    for (raw_value,) in struct.iter_unpack("<H", frame):
        sample = raw_value & mask
        if pixel_representation and sample & sign_bit:
            sample -= signed_range
        yield sample


def _iter_rescaled_samples(frame: bytes, dicom_image: _DicomImage):
    for sample in _iter_samples(
        frame,
        dicom_image.bits_allocated,
        dicom_image.bits_stored,
        dicom_image.pixel_representation,
    ):
        yield sample * dicom_image.rescale_slope + dicom_image.rescale_intercept


def _dicom_frame_bytes(dicom_image: _DicomImage) -> bytes:
    bytes_per_sample = dicom_image.bits_allocated // 8
    frame_size = dicom_image.rows * dicom_image.columns * bytes_per_sample
    if len(dicom_image.pixel_data) < frame_size:
        raise DicomPreviewError("Блок пиксельных данных DICOM неполный.")
    return dicom_image.pixel_data[:frame_size]


def _scale_to_byte(value: float, low: float, high: float) -> int:
    if value <= low:
        return 0
    if value >= high:
        return 255
    return int(round((value - low) * 255.0 / (high - low)))


def _downscale_grayscale_pixels(
    width: int,
    height: int,
    pixels: bytes,
    *,
    max_edge: int,
) -> tuple[int, int, bytes]:
    if width <= max_edge and height <= max_edge:
        return width, height, pixels

    scale = min(max_edge / width, max_edge / height)
    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))
    if target_width == width and target_height == height:
        return width, height, pixels

    scaled_pixels = bytearray(target_width * target_height)
    for target_y in range(target_height):
        source_y = min(height - 1, int(target_y * height / target_height))
        source_row_offset = source_y * width
        target_row_offset = target_y * target_width
        for target_x in range(target_width):
            source_x = min(width - 1, int(target_x * width / target_width))
            scaled_pixels[target_row_offset + target_x] = pixels[source_row_offset + source_x]

    return target_width, target_height, bytes(scaled_pixels)


def _build_grayscale_bmp(width: int, height: int, pixels: bytes) -> bytes:
    row_stride = (width + 3) & ~3
    image_size = row_stride * height
    palette = bytearray()
    for value in range(256):
        palette.extend((value, value, value, 0))

    pixel_data_offset = 14 + 40 + len(palette)
    file_size = pixel_data_offset + image_size
    bitmap = bytearray(file_size)

    struct.pack_into("<2sIHHI", bitmap, 0, b"BM", file_size, 0, 0, pixel_data_offset)
    struct.pack_into("<IIIHHIIIIII", bitmap, 14, 40, width, height, 1, 8, 0, image_size, 2835, 2835, 256, 0)
    bitmap[54:pixel_data_offset] = palette

    write_position = pixel_data_offset
    for row in range(height - 1, -1, -1):
        row_start = row * width
        bitmap[write_position : write_position + width] = pixels[row_start : row_start + width]
        write_position += row_stride

    return bytes(bitmap)

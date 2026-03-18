"""Типизированные контракты загрузки медицинских изображений"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from lmmed.core.models.analysis_mode import AnalysisMode


class ImageKind(str, Enum):
    DICOM = "dicom"
    RASTER = "raster"
    UNKNOWN = "unknown"


@dataclass(slots=True, frozen=True)
class ImageSize:
    width: int
    height: int


@dataclass(slots=True, frozen=True)
class PixelSpacing:
    row: float | None = None
    column: float | None = None
    unit: str = "mm"
    source: str = ""

    @property
    def is_defined(self) -> bool:
        return self.row is not None and self.column is not None


@dataclass(slots=True, frozen=True)
class ImageOrientation:
    rotation_degrees: int = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    exif_orientation: int | None = None
    view_position: str = ""
    patient_orientation: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class DicomImageMetadata:
    modality: str = ""
    patient_id: str = ""
    study_description: str = ""
    transfer_syntax_uid: str = ""
    photometric_interpretation: str = ""
    samples_per_pixel: int = 1
    bits_allocated: int = 0
    bits_stored: int = 0
    pixel_representation: int = 0
    window_center: float | None = None
    window_width: float | None = None
    rescale_slope: float | None = None
    rescale_intercept: float | None = None


@dataclass(slots=True, frozen=True)
class RasterImageMetadata:
    format_name: str = ""
    mime_type: str = ""
    color_mode: str = ""
    channel_names: tuple[str, ...] = ()
    dpi: tuple[float, float] | None = None


@dataclass(slots=True, frozen=True)
class ImageMetadata:
    mime_type: str = ""
    bit_depth: int | None = None
    pixel_spacing: PixelSpacing = field(default_factory=PixelSpacing)
    orientation: ImageOrientation = field(default_factory=ImageOrientation)
    dicom: DicomImageMetadata | None = None
    raster: RasterImageMetadata | None = None
    extras: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class PixelMatrix:
    size: ImageSize
    channels: int = 1
    data_type: str = "uint8"
    bit_depth: int = 8
    color_space: str = "grayscale"
    channel_names: tuple[str, ...] = ()
    normalized: bool = False
    values: bytes = b""


@dataclass(slots=True, frozen=True)
class MedicalImage:
    path: str
    file_name: str
    suffix: str
    kind: ImageKind
    size: ImageSize | None
    raw_bytes: bytes
    pixel_matrix: PixelMatrix | None = None
    metadata: ImageMetadata = field(default_factory=ImageMetadata)
    warnings: tuple[str, ...] = ()

    @property
    def bit_depth(self) -> int | None:
        return self.metadata.bit_depth

    @property
    def pixel_spacing(self) -> PixelSpacing:
        return self.metadata.pixel_spacing

    @property
    def orientation(self) -> ImageOrientation:
        return self.metadata.orientation


@dataclass(slots=True, frozen=True)
class AnalysisRequest:
    plugin_id: str
    mode: AnalysisMode
    image: MedicalImage

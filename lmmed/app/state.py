"""Общее состояние интерфейса настольного приложения"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from lmmed.core.models import AnalysisMode, AnalysisResult, ImageKind, ImageSize, MedicalImage

ORIGINAL_LAYER_KEY = "original_image"
ORIGINAL_LAYER_TITLE = "Снимок"


class ScreenStatus(str, Enum):
    IDLE = "idle"
    IMAGE_LOADED = "image_loaded"
    READY_TO_ANALYZE = "ready_to_analyze"
    ANALYZING = "analyzing"
    RESULT_READY = "result_ready"
    ERROR = "error"


@dataclass(slots=True, frozen=True)
class LayerItemView:
    key: str
    title: str
    description: str = ""


@dataclass(slots=True)
class AppState:
    selected_plugin: str | None = None
    selected_mode: AnalysisMode | None = None
    image_path: str | None = None
    image_source: bytes | None = None
    medical_image: MedicalImage | None = None
    image_size: ImageSize | None = None
    preview_image_size: ImageSize | None = None
    image_kind: ImageKind | None = None
    brightness: float = 0.0
    contrast: float = 0.0
    rotation_quarter_turns: int = 0
    mirror_horizontal: bool = False
    zoom_percent: int = 100
    status: ScreenStatus = ScreenStatus.IDLE
    status_message: str = "Загрузите изображение и выберите параметры анализа."
    result: AnalysisResult | None = None
    error_message: str | None = None
    layer_visibility: dict[str, bool] = field(default_factory=dict)

    @property
    def has_image(self) -> bool:
        return self.medical_image is not None or self.image_source is not None

    @property
    def can_analyze(self) -> bool:
        return bool(
            self.image_path
            and self.selected_plugin
            and AnalysisMode.from_value(self.selected_mode) is not None
            and self.status != ScreenStatus.ANALYZING
        )

    @property
    def can_transform_image(self) -> bool:
        return self.has_image

    @property
    def active_mode(self) -> AnalysisMode | None:
        selected_mode = AnalysisMode.from_value(self.selected_mode)
        if selected_mode is not None:
            return selected_mode
        if self.result is not None:
            return self.result.mode
        return None

    @property
    def has_analysis_layers(self) -> bool:
        active_mode = self.active_mode
        return bool(active_mode is not None and self.result and self.result.layers_for_mode(active_mode))

    @property
    def selected_mode_label(self) -> str:
        normalized_mode = AnalysisMode.from_value(self.selected_mode)
        if normalized_mode is not None:
            return normalized_mode.label
        if self.selected_mode is None:
            return "не выбран"
        return str(self.selected_mode)

    @property
    def available_layers(self) -> list[LayerItemView]:
        layers: list[LayerItemView] = []
        active_mode = self.active_mode

        if self.has_image:
            layers.append(LayerItemView(ORIGINAL_LAYER_KEY, ORIGINAL_LAYER_TITLE))

        if self.result is not None and active_mode is not None:
            layers.extend(
                LayerItemView(layer.key, layer.title, layer.description)
                for layer in self.result.layers_for_mode(active_mode)
            )

        return layers

    def is_layer_visible(self, layer_key: str, default: bool = True) -> bool:
        return self.layer_visibility.get(layer_key, default)

    def set_layer_visibility(self, layer_key: str, value: bool) -> None:
        self.layer_visibility[layer_key] = value

    def sync_layer_visibility(self) -> None:
        active_mode = self.active_mode
        if self.has_image:
            self.layer_visibility.setdefault(ORIGINAL_LAYER_KEY, True)
        else:
            self.layer_visibility.pop(ORIGINAL_LAYER_KEY, None)

        if self.result is not None and active_mode is not None:
            for layer in self.result.layers_for_mode(active_mode):
                self.layer_visibility.setdefault(layer.key, layer.visible_by_default)

    def show_only_original_layer(self) -> None:
        for layer in self.available_layers:
            self.layer_visibility[layer.key] = layer.key == ORIGINAL_LAYER_KEY

    def show_all_layers(self) -> None:
        for layer in self.available_layers:
            self.layer_visibility[layer.key] = True

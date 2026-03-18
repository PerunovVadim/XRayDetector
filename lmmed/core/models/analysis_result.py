"""Доменные модели результата анализа"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from lmmed.core.models.analysis_mode import ALL_ANALYSIS_MODES, AnalysisMode


def _is_visible_in_mode(visible_modes: tuple[AnalysisMode, ...], mode: AnalysisMode) -> bool:
    return mode in visible_modes


class NoticeSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(slots=True, frozen=True)
class ClassificationResult:
    label: str
    is_positive: bool | None
    confidence: float
    summary: str = ""


@dataclass(slots=True, frozen=True)
class MetricResult:
    key: str
    name: str
    value: float | int | str | bool | None
    display_value: str
    unit: str = ""
    reference_text: str = ""
    comment: str = ""
    is_abnormal: bool | None = None
    visible_modes: tuple[AnalysisMode, ...] = ALL_ANALYSIS_MODES


@dataclass(slots=True, frozen=True)
class ExplanationStep:
    key: str
    title: str
    description: str
    related_layer_keys: tuple[str, ...] = ()
    related_metric_keys: tuple[str, ...] = ()
    visible_modes: tuple[AnalysisMode, ...] = (AnalysisMode.EDUCATIONAL,)


@dataclass(slots=True, frozen=True)
class NoticeResult:
    key: str
    message: str
    severity: NoticeSeverity = NoticeSeverity.INFO
    visible_modes: tuple[AnalysisMode, ...] = ALL_ANALYSIS_MODES


@dataclass(slots=True, frozen=True)
class PointOverlay:
    x: float
    y: float
    radius: float = 5.0
    color: str = "#d32f2f"
    fill_color: str | None = None
    stroke_width: float = 1.5


@dataclass(slots=True, frozen=True)
class LineOverlay:
    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "#f59e0b"
    stroke_width: float = 2.5
    dash_pattern: tuple[float, ...] = ()


@dataclass(slots=True, frozen=True)
class PolylineOverlay:
    points: tuple[tuple[float, float], ...]
    color: str = "#2563eb"
    stroke_width: float = 2.5
    dash_pattern: tuple[float, ...] = ()


@dataclass(slots=True, frozen=True)
class TextOverlay:
    x: float
    y: float
    text: str
    color: str = "#0f172a"
    font_size: float = 14.0


@dataclass(slots=True, frozen=True)
class VisualizationLayer:
    key: str
    title: str
    description: str = ""
    visible_by_default: bool = True
    visible_modes: tuple[AnalysisMode, ...] = ALL_ANALYSIS_MODES
    primitives: tuple[PointOverlay | LineOverlay | PolylineOverlay | TextOverlay, ...] = ()


@dataclass(slots=True)
class AnalysisResult:
    plugin_id: str
    mode: AnalysisMode
    error: str = ""
    diagnosis: str = ""
    summary: str = ""
    classification: ClassificationResult | None = None
    metrics: list[MetricResult] = field(default_factory=list)
    explanation_steps: list[ExplanationStep] = field(default_factory=list)
    notices: list[NoticeResult] = field(default_factory=list)
    layers: list[VisualizationLayer] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        if self.classification is None:
            return 0.0
        return self.classification.confidence

    @property
    def is_pathology(self) -> bool | None:
        if self.classification is None:
            return None
        return self.classification.is_positive

    def metrics_for_mode(self, mode: AnalysisMode) -> list[MetricResult]:
        return [metric for metric in self.metrics if _is_visible_in_mode(metric.visible_modes, mode)]

    def explanation_steps_for_mode(self, mode: AnalysisMode) -> list[ExplanationStep]:
        return [step for step in self.explanation_steps if _is_visible_in_mode(step.visible_modes, mode)]

    def notices_for_mode(self, mode: AnalysisMode) -> list[NoticeResult]:
        return [notice for notice in self.notices if _is_visible_in_mode(notice.visible_modes, mode)]

    def layers_for_mode(self, mode: AnalysisMode) -> list[VisualizationLayer]:
        return [layer for layer in self.layers if _is_visible_in_mode(layer.visible_modes, mode)]

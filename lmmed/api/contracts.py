"""Вспомогательные функции для перевода типизированных моделей в JSON и обратно"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from lmmed.core.models import (
    ALL_ANALYSIS_MODES,
    AnalysisMode,
    AnalysisResult,
    ClassificationResult,
    ExplanationStep,
    LineOverlay,
    MetricResult,
    NoticeResult,
    NoticeSeverity,
    PointOverlay,
    PolylineOverlay,
    TextOverlay,
    VisualizationLayer,
)
from lmmed.core.registry import PluginDescriptor


JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
_T = TypeVar("_T")


class AnalysisTaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True, frozen=True)
class AnalysisTaskSnapshot:
    task_id: str
    plugin_id: str
    mode: AnalysisMode
    status: AnalysisTaskState
    error: str | None = None
    result_available: bool = False


def serialize_plugin_descriptor(plugin: PluginDescriptor) -> dict[str, JsonValue]:
    return {
        "plugin_id": plugin.plugin_id,
        "display_name": plugin.display_name,
        "description": plugin.description,
        "supported_modes": _serialize_modes(plugin.supported_modes),
    }


def deserialize_plugin_descriptor(payload: Mapping[str, object]) -> PluginDescriptor:
    return PluginDescriptor(
        plugin_id=str(payload.get("plugin_id", "")),
        display_name=str(payload.get("display_name", "")),
        description=str(payload.get("description", "")),
        supported_modes=_deserialize_modes(payload.get("supported_modes")),
    )


def serialize_analysis_task_snapshot(task: AnalysisTaskSnapshot) -> dict[str, JsonValue]:
    return {
        "task_id": task.task_id,
        "plugin_id": task.plugin_id,
        "mode": task.mode.value,
        "status": task.status.value,
        "error": task.error,
        "result_available": task.result_available,
    }


def deserialize_analysis_task_snapshot(payload: Mapping[str, object]) -> AnalysisTaskSnapshot:
    mode = _require_analysis_mode(payload.get("mode"), context="данных задачи")
    status = AnalysisTaskState(str(payload.get("status", AnalysisTaskState.PENDING.value)))
    return AnalysisTaskSnapshot(
        task_id=str(payload.get("task_id", "")),
        plugin_id=str(payload.get("plugin_id", "")),
        mode=mode,
        status=status,
        error=_optional_str(payload.get("error")),
        result_available=bool(payload.get("result_available", False)),
    )


def serialize_analysis_result(result: AnalysisResult) -> dict[str, JsonValue]:
    return {
        "plugin_id": result.plugin_id,
        "mode": result.mode.value,
        "error": result.error,
        "diagnosis": result.diagnosis,
        "summary": result.summary,
        "classification": None if result.classification is None else _serialize_classification(result.classification),
        "metrics": [_serialize_metric(metric) for metric in result.metrics],
        "explanation_steps": [_serialize_explanation_step(step) for step in result.explanation_steps],
        "notices": [_serialize_notice(notice) for notice in result.notices],
        "layers": [_serialize_layer(layer) for layer in result.layers],
    }


def deserialize_analysis_result(payload: Mapping[str, object]) -> AnalysisResult:
    return AnalysisResult(
        plugin_id=str(payload.get("plugin_id", "")),
        mode=_require_analysis_mode(payload.get("mode"), context="данных"),
        error=str(payload.get("error", "")),
        diagnosis=str(payload.get("diagnosis", "")),
        summary=str(payload.get("summary", "")),
        classification=_deserialize_optional_mapping(payload.get("classification"), _deserialize_classification),
        metrics=_deserialize_mapping_items(payload, "metrics", _deserialize_metric),
        explanation_steps=_deserialize_mapping_items(payload, "explanation_steps", _deserialize_explanation_step),
        notices=_deserialize_mapping_items(payload, "notices", _deserialize_notice),
        layers=_deserialize_mapping_items(payload, "layers", _deserialize_layer),
    )


def _serialize_modes(modes: tuple[AnalysisMode, ...]) -> list[JsonValue]:
    return [mode.value for mode in modes]


def _deserialize_modes(value: object) -> tuple[AnalysisMode, ...]:
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(mode for item in value if (mode := AnalysisMode.from_value(item)) is not None)


def _visible_modes_or_default(modes: tuple[AnalysisMode, ...]) -> tuple[AnalysisMode, ...]:
    return modes or ALL_ANALYSIS_MODES


def _require_analysis_mode(value: object, *, context: str) -> AnalysisMode:
    mode = AnalysisMode.from_value(value)
    if mode is None:
        raise ValueError(f"Неподдерживаемый режим анализа в {context}: {value!r}")
    return mode


def _serialize_classification(classification: ClassificationResult) -> dict[str, JsonValue]:
    return {
        "label": classification.label,
        "is_positive": classification.is_positive,
        "confidence": classification.confidence,
        "summary": classification.summary,
    }


def _deserialize_classification(payload: Mapping[str, object]) -> ClassificationResult:
    return ClassificationResult(
        label=str(payload.get("label", "")),
        is_positive=_optional_bool(payload.get("is_positive")),
        confidence=float(payload.get("confidence", 0.0)),
        summary=str(payload.get("summary", "")),
    )


def _serialize_metric(metric: MetricResult) -> dict[str, JsonValue]:
    return {
        "key": metric.key,
        "name": metric.name,
        "value": metric.value,
        "display_value": metric.display_value,
        "unit": metric.unit,
        "reference_text": metric.reference_text,
        "comment": metric.comment,
        "is_abnormal": metric.is_abnormal,
        "visible_modes": _serialize_modes(metric.visible_modes),
    }


def _deserialize_metric(payload: Mapping[str, object]) -> MetricResult:
    return MetricResult(
        key=str(payload.get("key", "")),
        name=str(payload.get("name", "")),
        value=payload.get("value"),
        display_value=str(payload.get("display_value", "")),
        unit=str(payload.get("unit", "")),
        reference_text=str(payload.get("reference_text", "")),
        comment=str(payload.get("comment", "")),
        is_abnormal=_optional_bool(payload.get("is_abnormal")),
        visible_modes=_visible_modes_or_default(_deserialize_modes(payload.get("visible_modes"))),
    )


def _serialize_explanation_step(step: ExplanationStep) -> dict[str, JsonValue]:
    return {
        "key": step.key,
        "title": step.title,
        "description": step.description,
        "related_layer_keys": list(step.related_layer_keys),
        "related_metric_keys": list(step.related_metric_keys),
        "visible_modes": _serialize_modes(step.visible_modes),
    }


def _deserialize_explanation_step(payload: Mapping[str, object]) -> ExplanationStep:
    return ExplanationStep(
        key=str(payload.get("key", "")),
        title=str(payload.get("title", "")),
        description=str(payload.get("description", "")),
        related_layer_keys=_string_tuple(payload.get("related_layer_keys")),
        related_metric_keys=_string_tuple(payload.get("related_metric_keys")),
        visible_modes=_visible_modes_or_default(_deserialize_modes(payload.get("visible_modes"))),
    )


def _serialize_notice(notice: NoticeResult) -> dict[str, JsonValue]:
    return {
        "key": notice.key,
        "message": notice.message,
        "severity": notice.severity.value,
        "visible_modes": _serialize_modes(notice.visible_modes),
    }


def _deserialize_notice(payload: Mapping[str, object]) -> NoticeResult:
    severity = NoticeSeverity(str(payload.get("severity", NoticeSeverity.INFO.value)))
    return NoticeResult(
        key=str(payload.get("key", "")),
        message=str(payload.get("message", "")),
        severity=severity,
        visible_modes=_visible_modes_or_default(_deserialize_modes(payload.get("visible_modes"))),
    )


def _serialize_layer(layer: VisualizationLayer) -> dict[str, JsonValue]:
    return {
        "key": layer.key,
        "title": layer.title,
        "description": layer.description,
        "visible_by_default": layer.visible_by_default,
        "visible_modes": _serialize_modes(layer.visible_modes),
        "primitives": [_serialize_primitive(primitive) for primitive in layer.primitives],
    }


def _deserialize_layer(payload: Mapping[str, object]) -> VisualizationLayer:
    return VisualizationLayer(
        key=str(payload.get("key", "")),
        title=str(payload.get("title", "")),
        description=str(payload.get("description", "")),
        visible_by_default=bool(payload.get("visible_by_default", True)),
        visible_modes=_visible_modes_or_default(_deserialize_modes(payload.get("visible_modes"))),
        primitives=tuple(_deserialize_primitive(primitive) for primitive in _mapping_list(payload.get("primitives"))),
    )


def _serialize_primitive(primitive: object) -> dict[str, JsonValue]:
    if isinstance(primitive, PointOverlay):
        return {
            "type": "point",
            "x": primitive.x,
            "y": primitive.y,
            "radius": primitive.radius,
            "color": primitive.color,
            "fill_color": primitive.fill_color,
            "stroke_width": primitive.stroke_width,
        }

    if isinstance(primitive, LineOverlay):
        return {
            "type": "line",
            "x1": primitive.x1,
            "y1": primitive.y1,
            "x2": primitive.x2,
            "y2": primitive.y2,
            "color": primitive.color,
            "stroke_width": primitive.stroke_width,
            "dash_pattern": list(primitive.dash_pattern),
        }

    if isinstance(primitive, PolylineOverlay):
        return {
            "type": "polyline",
            "points": [[x, y] for x, y in primitive.points],
            "color": primitive.color,
            "stroke_width": primitive.stroke_width,
            "dash_pattern": list(primitive.dash_pattern),
        }

    if isinstance(primitive, TextOverlay):
        return {
            "type": "text",
            "x": primitive.x,
            "y": primitive.y,
            "text": primitive.text,
            "color": primitive.color,
            "font_size": primitive.font_size,
        }

    raise TypeError(f"Неподдерживаемый примитив оверлея: {primitive!r}")


def _deserialize_primitive(payload: Mapping[str, object]) -> PointOverlay | LineOverlay | PolylineOverlay | TextOverlay:
    primitive_type = str(payload.get("type", ""))
    if primitive_type == "point":
        return PointOverlay(
            x=float(payload.get("x", 0.0)),
            y=float(payload.get("y", 0.0)),
            radius=float(payload.get("radius", 5.0)),
            color=str(payload.get("color", "#d32f2f")),
            fill_color=_optional_str(payload.get("fill_color")),
            stroke_width=float(payload.get("stroke_width", 1.5)),
        )

    if primitive_type == "line":
        return LineOverlay(
            x1=float(payload.get("x1", 0.0)),
            y1=float(payload.get("y1", 0.0)),
            x2=float(payload.get("x2", 0.0)),
            y2=float(payload.get("y2", 0.0)),
            color=str(payload.get("color", "#f59e0b")),
            stroke_width=float(payload.get("stroke_width", 2.5)),
            dash_pattern=_float_tuple(payload.get("dash_pattern")),
        )

    if primitive_type == "polyline":
        return PolylineOverlay(
            points=tuple(_point_tuple(point) for point in _iterable(payload.get("points"))),
            color=str(payload.get("color", "#2563eb")),
            stroke_width=float(payload.get("stroke_width", 2.5)),
            dash_pattern=_float_tuple(payload.get("dash_pattern")),
        )

    if primitive_type == "text":
        return TextOverlay(
            x=float(payload.get("x", 0.0)),
            y=float(payload.get("y", 0.0)),
            text=str(payload.get("text", "")),
            color=str(payload.get("color", "#0f172a")),
            font_size=float(payload.get("font_size", 14.0)),
        )

    raise ValueError(f"Неподдерживаемый тип примитива оверлея: {primitive_type!r}")


def _deserialize_optional_mapping(
    value: object,
    loader: Callable[[Mapping[str, object]], _T],
) -> _T | None:
    return loader(value) if isinstance(value, Mapping) else None


def _deserialize_mapping_items(
    payload: Mapping[str, object],
    key: str,
    loader: Callable[[Mapping[str, object]], _T],
) -> list[_T]:
    return [loader(item) for item in _mapping_list(payload.get(key))]


def _mapping_list(value: object) -> list[Mapping[str, object]]:
    return [item for item in _iterable(value) if isinstance(item, Mapping)]


def _string_tuple(value: object) -> tuple[str, ...]:
    return tuple(str(item) for item in _iterable(value))


def _float_tuple(value: object) -> tuple[float, ...]:
    return tuple(float(item) for item in _iterable(value))


def _point_tuple(value: object) -> tuple[float, float]:
    items = _iterable(value)
    return (float(items[0]), float(items[1])) if len(items) >= 2 else (0.0, 0.0)


def _iterable(value: object) -> list[object]:
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes, bytearray, Mapping)):
        return []
    return list(value)


def _optional_bool(value: object) -> bool | None:
    if isinstance(value, str):
        return {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}.get(
            value.strip().lower()
        )
    return None if value is None or not isinstance(value, (bool, int, float)) else bool(value)


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)

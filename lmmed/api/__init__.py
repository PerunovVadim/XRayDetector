"""Вспомогательные REST-контракты, общие для клиента и сервера анализа"""

from .contracts import (
    AnalysisTaskSnapshot,
    AnalysisTaskState,
    deserialize_analysis_result,
    deserialize_analysis_task_snapshot,
    deserialize_plugin_descriptor,
    serialize_analysis_result,
    serialize_analysis_task_snapshot,
    serialize_plugin_descriptor,
)

__all__ = [
    "AnalysisTaskSnapshot",
    "AnalysisTaskState",
    "deserialize_analysis_result",
    "deserialize_analysis_task_snapshot",
    "deserialize_plugin_descriptor",
    "serialize_analysis_result",
    "serialize_analysis_task_snapshot",
    "serialize_plugin_descriptor",
]

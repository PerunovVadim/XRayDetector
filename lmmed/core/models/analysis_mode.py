"""Общие режимы анализа, используемые ядром и интерфейсом"""

from __future__ import annotations

from enum import Enum


class AnalysisMode(str, Enum):
    CLINICAL = "clinical"
    EDUCATIONAL = "educational"

    @classmethod
    def from_value(cls, value: object) -> AnalysisMode | None:
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value)
            except ValueError:
                return None
        return None

    @property
    def label(self) -> str:
        labels = {
            AnalysisMode.CLINICAL: "Клиническая",
            AnalysisMode.EDUCATIONAL: "Обучающая",
        }
        return labels[self]


ALL_ANALYSIS_MODES: tuple[AnalysisMode, ...] = (
    AnalysisMode.CLINICAL,
    AnalysisMode.EDUCATIONAL,
)

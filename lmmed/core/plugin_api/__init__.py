"""Интерфейсы плагинов для модулей предметного анализа"""

from __future__ import annotations

import abc

from lmmed.core.models import ALL_ANALYSIS_MODES, AnalysisRequest, AnalysisResult, AnalysisMode


class IPlugin(abc.ABC):
    PLUGIN_ID = "unknown"
    PLUGIN_NAME = "Безымянный плагин"
    PLUGIN_DESCRIPTION = ""
    SUPPORTED_MODES: tuple[AnalysisMode, ...] = ALL_ANALYSIS_MODES

    @abc.abstractmethod
    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        raise NotImplementedError


__all__ = ["IPlugin"]

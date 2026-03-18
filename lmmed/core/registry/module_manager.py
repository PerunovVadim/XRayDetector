"""Контракты для обнаружения и запуска плагинов"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from lmmed.core.models import AnalysisMode, AnalysisRequest, AnalysisResult


@dataclass(slots=True, frozen=True)
class PluginDescriptor:
    plugin_id: str
    display_name: str
    description: str = ""
    supported_modes: tuple[AnalysisMode, ...] = ()


class IModuleManager(abc.ABC):
    @abc.abstractmethod
    def discover(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def execute(self, plugin_id: str, request: AnalysisRequest) -> AnalysisResult:
        raise NotImplementedError

    @abc.abstractmethod
    def reload(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def get_available_plugins(self) -> list[PluginDescriptor]:
        raise NotImplementedError

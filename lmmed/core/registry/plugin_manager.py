"""Стандартное обнаружение и выполнение плагинов во время работы"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import lmmed.plugins as plugins
from lmmed.core.models import ALL_ANALYSIS_MODES, AnalysisRequest, AnalysisResult
from lmmed.core.plugin_api import IPlugin
from lmmed.core.registry.module_manager import IModuleManager, PluginDescriptor


class PluginManager(IModuleManager):
    def __init__(self) -> None:
        self._registry: dict[str, type[IPlugin]] = {}
        self.discover()

    def discover(self) -> None:
        for _, name, _ in pkgutil.iter_modules(plugins.__path__):
            try:
                package = importlib.import_module(f"lmmed.plugins.{name}")
                for _, attr in inspect.getmembers(package, inspect.isclass):
                    if not issubclass(attr, IPlugin) or attr is IPlugin:
                        continue

                    plugin_id = getattr(attr, "PLUGIN_ID", None) or getattr(attr, "ANALYSIS_TYPE", None)
                    if plugin_id:
                        self._registry[plugin_id] = attr
                        print(f"[OK] Загружен плагин: {attr.PLUGIN_NAME} ({plugin_id})")
            except Exception as error:
                print(f"[ERR] Ошибка загрузки плагина {name}: {error}")

    def get_available_plugins(self) -> list[PluginDescriptor]:
        return [
            PluginDescriptor(
                plugin_id=plugin_id,
                display_name=plugin.PLUGIN_NAME,
                description=getattr(plugin, "PLUGIN_DESCRIPTION", ""),
                supported_modes=tuple(getattr(plugin, "SUPPORTED_MODES", ALL_ANALYSIS_MODES)),
            )
            for plugin_id, plugin in sorted(self._registry.items())
        ]

    def execute(self, plugin_id: str, request: AnalysisRequest) -> AnalysisResult:
        plugin_cls = self._registry.get(plugin_id)
        if plugin_cls is None:
            return AnalysisResult(
                plugin_id=plugin_id,
                mode=request.mode,
                error=f"Плагин типа '{plugin_id}' не найден",
                diagnosis="Анализ не выполнен",
            )

        supported_modes = tuple(getattr(plugin_cls, "SUPPORTED_MODES", ALL_ANALYSIS_MODES))
        if request.mode not in supported_modes:
            return AnalysisResult(
                plugin_id=plugin_id,
                mode=request.mode,
                error=f"Режим '{request.mode.value}' не поддерживается плагином '{plugin_id}'",
                diagnosis="Анализ не выполнен",
            )

        try:
            plugin_instance = plugin_cls()
            return plugin_instance.analyze(request)
        except Exception as error:
            return AnalysisResult(
                plugin_id=plugin_id,
                mode=request.mode,
                error=str(error),
                diagnosis="Анализ не выполнен",
            )

    def reload(self) -> None:
        self._registry.clear()
        self.discover()

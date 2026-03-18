"""Базовый сервис анализа, который направляет запросы в плагины"""

from __future__ import annotations

from lmmed.core.models import AnalysisMode, AnalysisRequest, AnalysisResult, MedicalImage
from lmmed.core.registry import IModuleManager, PluginDescriptor, PluginManager
from lmmed.core.services.image_processor import IImageProcessor, MedicalImageProcessor


class AnalyzeCore:
    def __init__(
        self,
        module_manager: IModuleManager | None = None,
        image_processor: IImageProcessor | None = None,
    ):
        self.module_manager = module_manager or PluginManager()
        self.image_processor = image_processor or MedicalImageProcessor()

    def analyze(self, file_path: str, plugin_id: str, mode: AnalysisMode | str) -> AnalysisResult:
        normalized_mode = self._require_mode(mode)
        try:
            image = self.image_processor.load_image(file_path)
            return self.analyze_image(image=image, plugin_id=plugin_id, mode=normalized_mode)
        except FileNotFoundError:
            return AnalysisResult(
                plugin_id=plugin_id,
                mode=normalized_mode,
                error=f"Файл не найден: {file_path}",
                diagnosis="Анализ не выполнен",
            )
        except Exception as error:
            return AnalysisResult(
                plugin_id=plugin_id,
                mode=normalized_mode,
                error=f"Ошибка ядра: {error}",
                diagnosis="Анализ не выполнен",
            )

    def analyze_image(self, image: MedicalImage, plugin_id: str, mode: AnalysisMode | str) -> AnalysisResult:
        normalized_mode = self._require_mode(mode)
        request = AnalysisRequest(plugin_id=plugin_id, mode=normalized_mode, image=image)
        try:
            return self.module_manager.execute(plugin_id=plugin_id, request=request)
        except Exception as error:
            return AnalysisResult(
                plugin_id=plugin_id,
                mode=normalized_mode,
                error=f"Ошибка модуля: {error}",
                diagnosis="Анализ не выполнен",
            )

    def reload_plugins(self) -> None:
        self.module_manager.reload()

    def get_available_plugins(self) -> list[PluginDescriptor]:
        return self.module_manager.get_available_plugins()

    def get_available_analyses(self) -> list[PluginDescriptor]:
        return self.get_available_plugins()

    @staticmethod
    def _require_mode(mode: AnalysisMode | str) -> AnalysisMode:
        normalized_mode = AnalysisMode.from_value(mode)
        if normalized_mode is None:
            raise ValueError(f"Неподдерживаемый режим анализа: {mode!r}")
        return normalized_mode

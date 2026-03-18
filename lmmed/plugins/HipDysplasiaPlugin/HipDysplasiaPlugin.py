"""Плагин анализа дисплазии тазобедренных суставов."""

from __future__ import annotations

import os
from pathlib import Path

from lmmed.core.models import (
    ALL_ANALYSIS_MODES,
    AnalysisMode,
    AnalysisRequest,
    AnalysisResult,
    ClassificationResult,
    MetricResult,
    NoticeResult,
    NoticeSeverity,
    VisualizationLayer,
)
from lmmed.core.plugin_api import IPlugin

from .KeypointDetector import LandmarkDetectionOutput, LandmarkDetector


class HipDysplasiaPlugin(IPlugin):
    """Плагин анализа снимков на предмет дисплазии тазобедренных суставов."""

    PLUGIN_ID = "hip_dysplasia"
    PLUGIN_NAME = "Дисплазия тазобедренных суставов"
    PLUGIN_DESCRIPTION = (
        "Автоматическое определение ориентиров, расчёт метрик и классификация "
        "признаков дисплазии тазобедренных суставов"
    )
    SUPPORTED_MODES: tuple[AnalysisMode, ...] = ALL_ANALYSIS_MODES

    _MODEL_PATH_ENV_NAMES = (
        "LMMED_HIP_DYSPLASIA_MODEL_PATH",
        "LMMED_LANDMARK_MODEL_PATH",
    )

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        num_keypoints: int = 4,
        img_size: int = 512,
        backbone_name: str = "tf_efficientnetv2_m",
        use_tta: bool = True,
    ) -> None:
        self._model_path = model_path or self._resolve_default_model_path()
        self._detector = LandmarkDetector(
            model_path=self._model_path,
            device=device,
            num_keypoints=num_keypoints,
            img_size=img_size,
            backbone_name=backbone_name,
        )
        self._use_tta = use_tta
        self._initialized = False
        self._classifier: object | None = None

    @classmethod
    def _resolve_default_model_path(cls) -> str | None:
        for env_name in cls._MODEL_PATH_ENV_NAMES:
            env_path = os.getenv(env_name, "").strip()
            if env_path:
                return env_path

        plugin_dir = Path(__file__).resolve().parent
        for pattern in ("*.pth", "*.pt"):
            matches = sorted(path for path in plugin_dir.glob(pattern) if path.is_file())
            if matches:
                return str(matches[0])
        return None

    def initialize(self) -> None:
        """Явная загрузка модели в память."""
        if self._initialized:
            return
        self._detector.load()
        self._initialized = True

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        medical_image = request.image
        if medical_image.pixel_matrix is None or medical_image.size is None:
            return self._error_result(
                mode=request.mode,
                error="Изображение не содержит пиксельной матрицы для анализа тазобедренных суставов",
                notice_key="no_pixel_matrix",
            )

        if not self._initialized:
            try:
                self.initialize()
            except Exception as error:
                return self._error_result(
                    mode=request.mode,
                    error=f"Не удалось инициализировать модель анализа дисплазии: {error}",
                    notice_key="detector_init_failed",
                )

        try:
            detection_output = self._detector.detect(
                medical_image,
                use_tta=self._use_tta,
                clip_to_image=True,
            )
        except Exception as error:
            return self._error_result(
                mode=request.mode,
                error=f"Ошибка детекции ориентиров: {type(error).__name__}: {error}",
                notice_key="detection_error",
            )

        metrics: list[MetricResult] = []
        classification: ClassificationResult | None = None
        notices = [
            NoticeResult(
                key="detection_complete",
                message=f"Обнаружено {len(detection_output.points)} анатомических ориентиров",
                severity=NoticeSeverity.INFO,
            )
        ]
        try:
            metrics = self._detector.build_metrics(medical_image, detection_output.coords_px)
        except Exception as error:
            notices.append(
                NoticeResult(
                    key="metrics_unavailable",
                    message=f"Метрики не рассчитаны: {error}",
                    severity=NoticeSeverity.WARNING,
                )
            )

        try:
            classifier = self._get_classifier()
            classification = classifier.classify(medical_image)
            notices.append(
                NoticeResult(
                    key="classification_complete",
                    message=(
                        f"Классификация: {classification.label} "
                        f"(уверенность {classification.confidence:.2f})"
                    ),
                    severity=NoticeSeverity.INFO,
                )
            )
        except Exception as error:
            notices.append(
                NoticeResult(
                    key="classification_unavailable",
                    message=f"Классификация не выполнена: {error}",
                    severity=NoticeSeverity.WARNING,
                )
            )

        return AnalysisResult(
            plugin_id=self.PLUGIN_ID,
            mode=request.mode,
            summary=self._build_summary(detection_output, classification),
            diagnosis=self._build_diagnosis(classification),
            classification=classification,
            metrics=metrics,
            layers=self._build_layers(detection_output),
            notices=notices,
        )

    @staticmethod
    def _build_summary(
        output: LandmarkDetectionOutput,
        classification: ClassificationResult | None,
    ) -> str:
        summary = f"Обнаружено {len(output.points)} анатомических ориентиров и выполнен расчёт метрик."
        if classification is None:
            return summary
        return f"{summary} Классификация: {classification.label}."

    @staticmethod
    def _build_diagnosis(classification: ClassificationResult | None) -> str:
        if classification is None:
            return "Анализ тазобедренных суставов выполнен"
        return classification.label

    def _build_layers(self, output: LandmarkDetectionOutput) -> list[VisualizationLayer]:
        layers: list[VisualizationLayer] = []

        if output.points:
            layers.append(
                VisualizationLayer(
                    key="landmarks_points",
                    title="Анатомические точки",
                    description="Детектированные ключевые анатомические ориентиры",
                    visible_by_default=True,
                    visible_modes=ALL_ANALYSIS_MODES,
                    primitives=output.points,
                )
            )

        if output.lines:
            layers.append(
                VisualizationLayer(
                    key="landmarks_connections",
                    title="Соединения точек",
                    description="Линии между последовательными ландмарками",
                    visible_by_default=True,
                    visible_modes=ALL_ANALYSIS_MODES,
                    primitives=output.lines,
                )
            )

        if output.labels:
            layers.append(
                VisualizationLayer(
                    key="landmarks_labels",
                    title="Номера точек",
                    description="Нумерация детектированных ландмарок",
                    visible_by_default=False,
                    visible_modes=ALL_ANALYSIS_MODES,
                    primitives=output.labels,
                )
            )

        return layers

    def _error_result(self, *, mode: AnalysisMode, error: str, notice_key: str) -> AnalysisResult:
        return AnalysisResult(
            plugin_id=self.PLUGIN_ID,
            mode=mode,
            error=error,
            diagnosis="Анализ не выполнен",
            notices=[
                NoticeResult(
                    key=notice_key,
                    message=error,
                    severity=NoticeSeverity.ERROR,
                )
            ],
        )

    def _get_classifier(self):
        if self._classifier is None:
            from .classifier_module import MedicalImageClassifier

            self._classifier = MedicalImageClassifier(
                classification_result_factory=ClassificationResult,
            )
        return self._classifier

    @property
    def is_ready(self) -> bool:
        """Проверяет, готов ли плагин к анализу."""
        return self._initialized and self._detector.ready


__all__ = ["HipDysplasiaPlugin"]

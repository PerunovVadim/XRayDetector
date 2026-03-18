"""Расчёт метрик на основе детектированных ландмарок."""

from __future__ import annotations

import math
from dataclasses import dataclass

from lmmed.core.models import MedicalImage, MetricResult, PixelSpacing


@dataclass(slots=True, frozen=True)
class LandmarkMetrics:
    """Рассчитанные метрики на основе ландмарок."""

    hilgenreiner_length_mm: float
    acetabular_angle_left_deg: float
    acetabular_angle_right_deg: float
    coords_px: tuple[tuple[float, float], ...]


class LandmarkMetricsCalculator:
    """Калькулятор метрик для четырёх детектированных ландмарок."""

    KEY_HILGENREINER_LENGTH = "hilgenreiner_length"
    KEY_ACETABULAR_ANGLE_LEFT = "acetabular_angle_left"
    KEY_ACETABULAR_ANGLE_RIGHT = "acetabular_angle_right"
    DEFAULT_SPACING_MM = 1.0

    def __init__(self, pixel_spacing: PixelSpacing | None = None) -> None:
        self.pixel_spacing = pixel_spacing

    def _get_pixel_spacing_mm(self) -> tuple[float, float]:
        """Возвращает шаг пикселя в мм как `(x_mm, y_mm)`."""
        spacing = self.pixel_spacing
        if spacing is None:
            return self.DEFAULT_SPACING_MM, self.DEFAULT_SPACING_MM

        # Современный контракт ядра: column отвечает за ось X, row за ось Y.
        if spacing.column is not None and spacing.row is not None:
            return float(spacing.column), float(spacing.row)

        # Защищаемся на случай совместимости со старыми структурами.
        legacy_pair = getattr(spacing, "mm_per_pixel", None)
        if isinstance(legacy_pair, (tuple, list)) and len(legacy_pair) >= 2:
            return float(legacy_pair[0]), float(legacy_pair[1])
        if isinstance(legacy_pair, (int, float)):
            value = float(legacy_pair)
            return value, value

        x_value = getattr(spacing, "x", None) or getattr(spacing, "mm_x", None)
        y_value = getattr(spacing, "y", None) or getattr(spacing, "mm_y", None)
        if x_value is not None and y_value is not None:
            return float(x_value), float(y_value)

        return self.DEFAULT_SPACING_MM, self.DEFAULT_SPACING_MM

    def _pixels_to_mm(self, dx_px: float, dy_px: float) -> tuple[float, float]:
        mm_per_pixel_x, mm_per_pixel_y = self._get_pixel_spacing_mm()
        return dx_px * mm_per_pixel_x, dy_px * mm_per_pixel_y

    def _calculate_distance_mm(self, p1: tuple[float, float], p2: tuple[float, float]) -> float:
        dx_mm, dy_mm = self._pixels_to_mm(p2[0] - p1[0], p2[1] - p1[1])
        return math.hypot(dx_mm, dy_mm)

    def _calculate_angle_between_vectors_deg(
        self,
        v1: tuple[float, float],
        v2: tuple[float, float],
    ) -> float:
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        norm1 = math.hypot(v1[0], v1[1])
        norm2 = math.hypot(v2[0], v2[1])
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0

        cos_angle = max(-1.0, min(1.0, dot / (norm1 * norm2)))
        return math.degrees(math.acos(cos_angle))

    def _calculate_reference_angle(
        self,
        base_start: tuple[float, float],
        base_end: tuple[float, float],
        anchor: tuple[float, float],
        target: tuple[float, float],
    ) -> float:
        base_vector = (base_end[0] - base_start[0], base_end[1] - base_start[1])
        side_vector = (target[0] - anchor[0], target[1] - anchor[1])
        angle = self._calculate_angle_between_vectors_deg(base_vector, side_vector)
        return min(angle, 180.0 - angle)

    def calculate(
        self,
        coords_px: list[tuple[float, float]] | tuple[tuple[float, float], ...],
        medical_image: MedicalImage,
    ) -> LandmarkMetrics:
        if len(coords_px) < 4:
            raise ValueError(f"Ожидается минимум 4 точки, получено: {len(coords_px)}")

        if self.pixel_spacing is None:
            self.pixel_spacing = medical_image.pixel_spacing

        p0, p1, p2, p3 = coords_px[0], coords_px[1], coords_px[2], coords_px[3]
        hilgenreiner_length = self._calculate_distance_mm(p0, p2)
        angle_left = self._calculate_reference_angle(p0, p2, p0, p1)
        angle_right = self._calculate_reference_angle(p2, p0, p2, p3)

        return LandmarkMetrics(
            hilgenreiner_length_mm=round(hilgenreiner_length, 2),
            acetabular_angle_left_deg=round(angle_left, 1),
            acetabular_angle_right_deg=round(angle_right, 1),
            coords_px=tuple((round(x, 1), round(y, 1)) for x, y in coords_px),
        )

    def to_metric_results(self, metrics: LandmarkMetrics) -> list[MetricResult]:
        mm_x, mm_y = self._get_pixel_spacing_mm()
        spacing_info = (
            f"{mm_x:.3f}×{mm_y:.3f} мм/пикс"
            if (mm_x, mm_y) != (self.DEFAULT_SPACING_MM, self.DEFAULT_SPACING_MM)
            else "1 мм/пикс (по умолчанию)"
        )

        return [
            MetricResult(
                key=self.KEY_HILGENREINER_LENGTH,
                name="Длина линии Хильгенрейнера",
                value=metrics.hilgenreiner_length_mm,
                display_value=f"{metrics.hilgenreiner_length_mm:.2f} мм",
                unit="мм",
                reference_text="Базовая линия между трирадиусными хрящами",
                comment=f"Конвертация из пикселей выполнена по шагу: {spacing_info}",
                is_abnormal=None,
            ),
            MetricResult(
                key=self.KEY_ACETABULAR_ANGLE_LEFT,
                name="Ацетабулярный угол слева",
                value=metrics.acetabular_angle_left_deg,
                display_value=f"{metrics.acetabular_angle_left_deg:.1f}°",
                unit="°",
                reference_text="< 30° у детей раннего возраста",
                comment="Угол между линией Хильгенрейнера и линией от левого Y-хряща к крыше впадины",
                is_abnormal=metrics.acetabular_angle_left_deg >= 30.0,
            ),
            MetricResult(
                key=self.KEY_ACETABULAR_ANGLE_RIGHT,
                name="Ацетабулярный угол справа",
                value=metrics.acetabular_angle_right_deg,
                display_value=f"{metrics.acetabular_angle_right_deg:.1f}°",
                unit="°",
                reference_text="< 30° у детей раннего возраста",
                comment="Угол между линией Хильгенрейнера и линией от правого Y-хряща к крыше впадины",
                is_abnormal=metrics.acetabular_angle_right_deg >= 30.0,
            ),
        ]


def calculate_landmark_metrics(
    coords_px: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    medical_image: MedicalImage,
) -> list[MetricResult]:
    """Возвращает рассчитанные метрики в формате `MetricResult`."""
    calculator = LandmarkMetricsCalculator()
    metrics = calculator.calculate(coords_px, medical_image)
    return calculator.to_metric_results(metrics)


__all__ = [
    "LandmarkMetrics",
    "LandmarkMetricsCalculator",
    "calculate_landmark_metrics",
]

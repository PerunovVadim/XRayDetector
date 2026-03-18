"""Контракт загрузчика изображений и универсальная реализация"""

from __future__ import annotations

import abc

from lmmed.core.models import MedicalImage
from lmmed.core.services.image_loading import load_medical_image


class IImageProcessor(abc.ABC):
    """Интерфейс для загрузки входных данных анализа."""

    @abc.abstractmethod
    def load_image(self, path: str) -> MedicalImage:
        """Возвращает изображение в унифицированном формате ядра."""


class MedicalImageProcessor(IImageProcessor):
    """Универсальный загрузчик DICOM и растровых снимков."""

    def load_image(self, path: str) -> MedicalImage:
        return load_medical_image(path)


# Обратная совместимость со старым именем сервиса.
DicomProcessor = MedicalImageProcessor

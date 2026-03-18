"""Вспомогательные функции для обнаружения плагинов."""

from .module_manager import IModuleManager, PluginDescriptor
from .plugin_manager import PluginManager

__all__ = ["IModuleManager", "PluginDescriptor", "PluginManager"]

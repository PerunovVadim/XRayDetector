"""Левая панель управления для интерфейса"""

from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtCore, QtWidgets

from lmmed.app.state import AppState, ScreenStatus
from lmmed.app.ui_qt import ui_settings as ui
from lmmed.core.models import AnalysisMode
from lmmed.core.registry import PluginDescriptor


class ControlPanel(QtWidgets.QWidget):
    def __init__(
        self,
        *,
        on_open_image: Callable[[], None],
        on_plugin_changed: Callable[[str | None], None],
        on_mode_changed: Callable[[AnalysisMode | None], None],
        on_brightness_input: Callable[[float], None],
        on_brightness_commit: Callable[[float], None],
        on_contrast_input: Callable[[float], None],
        on_contrast_commit: Callable[[float], None],
        on_analyze: Callable[[], None],
        on_clear: Callable[[], None],
        on_layer_changed: Callable[[str, bool], None],
        on_original_only: Callable[[], None],
        on_show_all_layers: Callable[[], None],
    ) -> None:
        super().__init__()
        self._on_plugin_changed = on_plugin_changed
        self._on_mode_changed = on_mode_changed
        self._on_brightness_input = on_brightness_input
        self._on_brightness_commit = on_brightness_commit
        self._on_contrast_input = on_contrast_input
        self._on_contrast_commit = on_contrast_commit
        self._on_layer_changed = on_layer_changed
        self._plugins: list[PluginDescriptor] = []
        self.layer_checkboxes: dict[str, QtWidgets.QCheckBox] = {}
        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_content = QtWidgets.QWidget()

        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet(
            """
            QScrollArea {
                background: transparent;
                border: none;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
            }
            """
        )
        self.scroll_area.setWidget(self.scroll_content)

        content_layout = QtWidgets.QVBoxLayout(self.scroll_content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(ui.LAYOUT_SPACING)

        self.main_panel = self._build_main_panel(on_open_image, on_analyze, on_clear)
        self.layers_panel = self._build_layers_panel(on_original_only, on_show_all_layers)
        self.main_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        self.layers_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.MinimumExpanding,
        )

        content_layout.addWidget(self.main_panel)
        content_layout.addWidget(self.layers_panel, stretch=1)
        content_layout.addStretch(1)
        root_layout.addWidget(self.scroll_area)

    def set_plugins(self, plugins: list[PluginDescriptor]) -> None:
        self._plugins = list(plugins)
        with QtCore.QSignalBlocker(self.plugin_dropdown):
            self.plugin_dropdown.clear()
            self.plugin_dropdown.addItem("Выберите модуль", None)
            for plugin in self._plugins:
                self.plugin_dropdown.addItem(plugin.display_name, plugin.plugin_id)

    def _build_main_panel(
        self,
        on_open_image: Callable[[], None],
        on_analyze: Callable[[], None],
        on_clear: Callable[[], None],
    ) -> QtWidgets.QFrame:
        panel = QtWidgets.QFrame()
        panel.setObjectName("PanelCard")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        title = QtWidgets.QLabel("Панель управления")
        title.setStyleSheet("font-size: 14pt; font-weight: 600;")

        section_label = QtWidgets.QLabel("Исследование")
        section_label.setObjectName("SectionLabel")

        self.open_button = QtWidgets.QPushButton("Открыть снимок")
        self.open_button.setProperty("variant", "primary")
        self.open_button.clicked.connect(lambda checked=False: on_open_image())
        self.open_button.setToolTip(
            "Поддерживаются PNG, JPG, JPEG, BMP, DICOM (.dcm, .dicom) и DICOM без расширения."
        )

        self.plugins_hint = QtWidgets.QLabel("Выберите модуль анализа.")
        self.plugins_hint.setObjectName("HintLabel")
        self.plugins_hint.setWordWrap(True)

        self.plugin_dropdown = QtWidgets.QComboBox()
        self.plugin_dropdown.addItem("Выберите модуль", None)
        self.plugin_dropdown.currentIndexChanged.connect(self._emit_plugin_changed)

        self.mode_dropdown = QtWidgets.QComboBox()
        self.mode_dropdown.addItem("Выберите режим", None)
        for mode in (AnalysisMode.CLINICAL, AnalysisMode.EDUCATIONAL):
            self.mode_dropdown.addItem(mode.label, mode)
        self.mode_dropdown.currentIndexChanged.connect(self._emit_mode_changed)

        self.study_hint = QtWidgets.QLabel("Выберите модуль и режим работы.")
        self.study_hint.setObjectName("HintLabel")
        self.study_hint.setWordWrap(True)

        brightness_block = self._build_slider_block(
            "Яркость",
            on_value_changed=self._on_brightness_slider_changed,
            on_slider_released=self._emit_brightness_commit,
        )
        self.brightness_slider, self.brightness_value_label = brightness_block

        contrast_block = self._build_slider_block(
            "Контраст",
            on_value_changed=self._on_contrast_slider_changed,
            on_slider_released=self._emit_contrast_commit,
        )
        self.contrast_slider, self.contrast_value_label = contrast_block

        actions_label = QtWidgets.QLabel("Действия")
        actions_label.setObjectName("SectionLabel")

        self.analyze_button = QtWidgets.QPushButton("Анализ")
        self.analyze_button.setProperty("variant", "primary")
        self.analyze_button.clicked.connect(lambda checked=False: on_analyze())

        self.clear_button = QtWidgets.QPushButton("Очистить")
        self.clear_button.setProperty("variant", "ghost")
        self.clear_button.clicked.connect(lambda checked=False: on_clear())

        self.panel_status = QtWidgets.QLabel("")
        self.panel_status.setObjectName("HintLabel")
        self.panel_status.setWordWrap(True)

        layout.addWidget(title)
        layout.addWidget(section_label)
        layout.addWidget(self.open_button)
        layout.addSpacing(6)
        layout.addWidget(self.plugins_hint)
        layout.addWidget(self.plugin_dropdown)
        layout.addWidget(self.mode_dropdown)
        layout.addSpacing(6)
        layout.addWidget(self.study_hint)

        layout.addSpacing(4)
        layout.addWidget(self._separator())
        layout.addLayout(self._slider_layout("Яркость", self.brightness_slider, self.brightness_value_label))
        layout.addLayout(self._slider_layout("Контраст", self.contrast_slider, self.contrast_value_label))
        layout.addWidget(self._separator())
        layout.addWidget(actions_label)
        layout.addWidget(self.analyze_button)
        layout.addWidget(self.clear_button)
        layout.addSpacing(6)
        layout.addWidget(self.panel_status)
        return panel

    def _build_layers_panel(
        self,
        on_original_only: Callable[[], None],
        on_show_all_layers: Callable[[], None],
    ) -> QtWidgets.QFrame:
        panel = QtWidgets.QFrame()
        panel.setObjectName("PanelCard")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        title = QtWidgets.QLabel("Слои")
        title.setStyleSheet("font-size: 14pt; font-weight: 600;")

        self.layers_placeholder = QtWidgets.QLabel("Загрузите снимок.")
        self.layers_placeholder.setObjectName("HintLabel")
        self.layers_placeholder.setWordWrap(True)

        self.layers_viewport = QtWidgets.QFrame()
        self.layers_viewport.setObjectName("ScrollViewport")
        viewport_layout = QtWidgets.QVBoxLayout(self.layers_viewport)
        viewport_layout.setContentsMargins(10, 8, 10, 8)
        viewport_layout.setSpacing(6)

        self.layers_scroll = QtWidgets.QScrollArea()
        self.layers_scroll.setWidgetResizable(True)
        self.layers_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.layers_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.layers_scroll.setWidget(self.layers_viewport)

        self.layers_content_layout = viewport_layout
        self.layers_content_layout.addWidget(self.layers_placeholder)
        self.layers_content_layout.addStretch(1)

        actions_row = QtWidgets.QHBoxLayout()
        actions_row.setSpacing(8)
        self.original_only_button = QtWidgets.QPushButton("Только снимок")
        self.original_only_button.clicked.connect(lambda checked=False: on_original_only())
        self.show_all_layers_button = QtWidgets.QPushButton("Показать все")
        self.show_all_layers_button.setProperty("variant", "accent")
        self.show_all_layers_button.clicked.connect(lambda checked=False: on_show_all_layers())
        actions_row.addWidget(self.original_only_button)
        actions_row.addWidget(self.show_all_layers_button)

        self.layers_actions_widget = QtWidgets.QWidget()
        self.layers_actions_widget.setLayout(actions_row)

        layout.addWidget(title)
        layout.addWidget(self.layers_scroll, stretch=1)
        layout.addWidget(self.layers_actions_widget)
        return panel

    def _build_slider_block(
        self,
        title: str,
        *,
        on_value_changed: Callable[[int], None],
        on_slider_released: Callable[[], None],
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        del title
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(-100, 100)
        slider.setSingleStep(5)
        slider.setPageStep(10)
        slider.valueChanged.connect(on_value_changed)
        slider.sliderReleased.connect(on_slider_released)

        value_label = QtWidgets.QLabel("0")
        value_label.setObjectName("MutedValueLabel")
        value_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        return slider, value_label

    def _slider_layout(
        self,
        title: str,
        slider: QtWidgets.QSlider,
        value_label: QtWidgets.QLabel,
    ) -> QtWidgets.QVBoxLayout:
        layout = QtWidgets.QVBoxLayout()
        layout.setSpacing(6)
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(8)
        label = QtWidgets.QLabel(title)
        label.setStyleSheet("font-weight: 500;")
        header.addWidget(label)
        header.addStretch(1)
        header.addWidget(value_label)
        layout.addLayout(header)
        layout.addWidget(slider)
        return layout

    def _separator(self) -> QtWidgets.QFrame:
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet("color: #d6dee7;")
        return line

    def sync(self, state: AppState) -> None:
        has_image = state.has_image
        available_layers = state.available_layers
        analysis_layers_count = max(0, len(available_layers) - 1)

        selected_plugin = self._selected_plugin(state.selected_plugin)
        selected_mode_value = AnalysisMode.from_value(state.selected_mode)
        supported_modes = selected_plugin.supported_modes if selected_plugin is not None else ()

        with QtCore.QSignalBlocker(self.plugin_dropdown):
            self.plugin_dropdown.setCurrentIndex(self._find_combo_data(self.plugin_dropdown, state.selected_plugin))
        with QtCore.QSignalBlocker(self.mode_dropdown):
            self.mode_dropdown.setCurrentIndex(self._find_combo_data(self.mode_dropdown, selected_mode_value))

        with QtCore.QSignalBlocker(self.brightness_slider):
            self.brightness_slider.setValue(int(round(state.brightness)))
        with QtCore.QSignalBlocker(self.contrast_slider):
            self.contrast_slider.setValue(int(round(state.contrast)))

        self.brightness_value_label.setText(str(int(round(state.brightness))))
        self.contrast_value_label.setText(str(int(round(state.contrast))))

        self.plugin_dropdown.setEnabled(bool(self._plugins))
        self.analyze_button.setEnabled(state.can_analyze)
        self.brightness_slider.setEnabled(has_image)
        self.contrast_slider.setEnabled(has_image)
        self.original_only_button.setEnabled(has_image)
        self.show_all_layers_button.setEnabled(analysis_layers_count > 0)
        self.layers_actions_widget.setVisible(analysis_layers_count > 0)

        if self._plugins:
            self.plugins_hint.setText(f"Доступно модулей: {len(self._plugins)}.")
        else:
            self.plugins_hint.setText("Модули анализа не обнаружены.")

        if selected_plugin is not None:
            mode_labels = ", ".join(mode.label for mode in supported_modes) if supported_modes else "не указаны"
            self.study_hint.setText(f"Модуль: {selected_plugin.display_name}. Поддерживаемые режимы: {mode_labels}.")
        else:
            self.study_hint.setText("Выберите модуль и режим работы.")

        if state.can_analyze:
            self._set_panel_status("Можно запускать анализ.", "#166534")
        elif state.status == ScreenStatus.ANALYZING:
            self._set_panel_status("Выполняется анализ.", "#1d4ed8")
        elif has_image:
            self._set_panel_status("Снимок загружен. Выберите модуль и режим.", ui.TEXT_SECONDARY)
        else:
            self._set_panel_status("Загрузите снимок.", ui.TEXT_SECONDARY)

        self._sync_layers(state)

    def _emit_plugin_changed(self, *_: object) -> None:
        plugin_id = self.plugin_dropdown.currentData()
        self._on_plugin_changed(plugin_id if isinstance(plugin_id, str) else None)

    def _emit_mode_changed(self, *_: object) -> None:
        self._on_mode_changed(AnalysisMode.from_value(self.mode_dropdown.currentData()))

    def _on_brightness_slider_changed(self, value: int) -> None:
        self.brightness_value_label.setText(str(value))
        self._on_brightness_input(float(value))

    def _emit_brightness_commit(self) -> None:
        self._on_brightness_commit(float(self.brightness_slider.value()))

    def _on_contrast_slider_changed(self, value: int) -> None:
        self.contrast_value_label.setText(str(value))
        self._on_contrast_input(float(value))

    def _emit_contrast_commit(self) -> None:
        self._on_contrast_commit(float(self.contrast_slider.value()))

    def _set_panel_status(self, message: str, color: str) -> None:
        self.panel_status.setText(message)
        self.panel_status.setStyleSheet(f"color: {color};")

    def _sync_layers(self, state: AppState) -> None:
        available_layers = state.available_layers
        while self.layers_content_layout.count():
            item = self.layers_content_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)

        if not available_layers:
            self.layers_content_layout.addWidget(self.layers_placeholder)
            self.layers_content_layout.addStretch(1)
            self.layer_checkboxes = {}
            return

        active_keys = {layer.key for layer in available_layers}
        for layer in available_layers:
            checkbox = self.layer_checkboxes.get(layer.key)
            if checkbox is None:
                checkbox = QtWidgets.QCheckBox(layer.title)
                checkbox.stateChanged.connect(
                    lambda value, layer_key=layer.key: self._on_layer_changed(
                        layer_key,
                        value == QtCore.Qt.CheckState.Checked.value,
                    )
                )
                self.layer_checkboxes[layer.key] = checkbox

            blocker = QtCore.QSignalBlocker(checkbox)
            checkbox.setText(layer.title)
            checkbox.setChecked(state.is_layer_visible(layer.key, True))
            checkbox.setToolTip(layer.description)
            del blocker
            self.layers_content_layout.addWidget(checkbox)

        self.layer_checkboxes = {
            key: checkbox
            for key, checkbox in self.layer_checkboxes.items()
            if key in active_keys
        }
        self.layers_content_layout.addStretch(1)

    def _find_combo_data(self, combo: QtWidgets.QComboBox, value: object) -> int:
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                return index
        return 0

    def _selected_plugin(self, plugin_id: str | None) -> PluginDescriptor | None:
        if not plugin_id:
            return None
        for plugin in self._plugins:
            if plugin.plugin_id == plugin_id:
                return plugin
        return None

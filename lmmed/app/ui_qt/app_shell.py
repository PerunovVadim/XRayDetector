"""Главная оболочка Qt-приложения"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from lmmed.api import AnalysisTaskSnapshot, AnalysisTaskState
from lmmed.app.api_client import AnalysisApiClient
from lmmed.app.state import AppState, ScreenStatus
from lmmed.app.ui_qt import ui_settings as ui
from lmmed.app.ui_qt.control_panel import ControlPanel
from lmmed.app.ui_qt.image_viewer import ImageViewer
from lmmed.app.ui_qt.results_tabs import ResultsTabs
from lmmed.core.models import AnalysisMode, AnalysisResult, MedicalImage
from lmmed.core.registry import PluginDescriptor
from lmmed.core.services import UPLOAD_FILE_EXTENSIONS, load_medical_image


class _WorkerSignals(QtCore.QObject):
    finished = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)


class _TaskWorker(QtCore.QRunnable):
    def __init__(self, run_id: int, task: Callable[[], object]) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.run_id = run_id
        self.task = task
        self.signals = _WorkerSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self.task()
        except Exception as error:
            details = str(error).strip() or error.__class__.__name__
            self.signals.failed.emit(self.run_id, f"{details}\n{traceback.format_exc()}")
            return
        self.signals.finished.emit(self.run_id, result)


class AppShell(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(ui.APP_TITLE)
        self.setMinimumSize(ui.WINDOW_MIN_WIDTH, ui.WINDOW_MIN_HEIGHT)
        self.resize(ui.WINDOW_DEFAULT_WIDTH, ui.WINDOW_DEFAULT_HEIGHT)
        self.setStyleSheet(ui.build_stylesheet())

        self.state = AppState()
        self.api_client = AnalysisApiClient()
        self.plugins: list[PluginDescriptor] = []
        self.thread_pool = QtCore.QThreadPool.globalInstance()
        self._active_workers: set[_TaskWorker] = set()
        self._loading_image = False
        self._image_load_run_id = 0
        self._plugins_load_run_id = 0
        self._analysis_run_id = 0
        self._analysis_task_id: str | None = None
        self._analysis_poll_in_flight = False
        self._results_panel_preset = ui.DEFAULT_RESULTS_PRESET
        self._results_panel_hidden = False
        self._results_panel_user_resized = False
        self._last_results_sizes: list[int] | None = None
        self._programmatic_splitter_change = False

        self._tone_timer = QtCore.QTimer(self)
        self._tone_timer.setSingleShot(True)
        self._tone_timer.setInterval(ui.TONE_UPDATE_INTERVAL_MS)
        self._tone_timer.timeout.connect(self._apply_tone_adjustments)

        self._analysis_poll_timer = QtCore.QTimer(self)
        self._analysis_poll_timer.setInterval(1000)
        self._analysis_poll_timer.timeout.connect(self._poll_active_analysis_task)

        self.control_panel = ControlPanel(
            on_open_image=self._open_image_dialog,
            on_plugin_changed=self._on_plugin_changed,
            on_mode_changed=self._on_mode_changed,
            on_brightness_input=self._on_brightness_input,
            on_brightness_commit=self._on_brightness_commit,
            on_contrast_input=self._on_contrast_input,
            on_contrast_commit=self._on_contrast_commit,
            on_analyze=self._on_analyze,
            on_clear=self._on_clear,
            on_layer_changed=self._on_layer_changed,
            on_original_only=self._on_original_only,
            on_show_all_layers=self._on_show_all_layers,
        )
        self.control_panel.set_plugins(self.plugins)

        self.image_viewer = ImageViewer(
            on_zoom_in=self._on_zoom_in,
            on_zoom_out=self._on_zoom_out,
            on_rotate_left=self._on_rotate_left,
            on_rotate_right=self._on_rotate_right,
            on_flip_horizontal=self._on_flip_horizontal,
            on_reset_view=self._on_reset_view,
            on_zoom_changed=self._on_zoom_changed,
        )

        self.results_tabs = ResultsTabs()
        self._build_status_bar_widgets()
        self._build_results_toolbar()
        self._build_layout()
        self._sync_view()

        QtCore.QTimer.singleShot(0, self._apply_initial_layout)
        QtCore.QTimer.singleShot(0, self._load_plugins_from_server)

    def _load_plugins_from_server(self) -> None:
        self._plugins_load_run_id += 1
        run_id = self._plugins_load_run_id
        worker = _TaskWorker(run_id, self.api_client.get_available_plugins)
        self._start_worker(
            worker,
            on_finished=self._handle_plugins_loaded,
            on_failed=self._handle_plugins_load_failed,
        )

    def _handle_plugins_loaded(self, run_id: int, result: object) -> None:
        if run_id != self._plugins_load_run_id or not isinstance(result, list):
            return

        self.plugins = [plugin for plugin in result if isinstance(plugin, PluginDescriptor)]
        if self.state.selected_plugin and not any(
            plugin.plugin_id == self.state.selected_plugin for plugin in self.plugins
        ):
            self.state.selected_plugin = None
            self.state.result = None

        self.control_panel.set_plugins(self.plugins)
        self._recompute_status()
        self._sync_view()

    def _handle_plugins_load_failed(self, run_id: int, message: str) -> None:
        if run_id != self._plugins_load_run_id:
            return

        self.plugins = []
        self.state.selected_plugin = None
        self.state.result = None
        self.control_panel.set_plugins(self.plugins)
        if not self.state.has_image:
            self.state.status_message = "Не удалось подключиться к локальному серверу анализа. Запустите server_main.py"
        self._sync_view()

    def _build_layout(self) -> None:
        central = QtWidgets.QWidget()
        central.setObjectName("AppRoot")
        self.setCentralWidget(central)

        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(ui.LAYOUT_MARGIN, ui.LAYOUT_MARGIN, ui.LAYOUT_MARGIN, ui.LAYOUT_MARGIN)
        root_layout.setSpacing(ui.LAYOUT_SPACING)

        self.top_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.top_splitter.setChildrenCollapsible(False)
        self.top_splitter.addWidget(self.control_panel)
        self.top_splitter.addWidget(self.image_viewer)
        self.top_splitter.setStretchFactor(0, 18)
        self.top_splitter.setStretchFactor(1, 82)
        self.control_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Ignored,
        )
        self.image_viewer.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Ignored,
        )
        self.top_splitter.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Ignored,
        )

        self.results_wrapper = QtWidgets.QFrame()
        self.results_wrapper.setObjectName("SurfaceCard")
        results_layout = QtWidgets.QVBoxLayout(self.results_wrapper)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(0)
        results_layout.addWidget(self.results_tabs, stretch=1)

        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(0)
        self.main_splitter.addWidget(self.top_splitter)
        self.main_splitter.addWidget(self.results_wrapper)
        self.main_splitter.setStretchFactor(0, 78)
        self.main_splitter.setStretchFactor(1, 22)
        self.main_splitter.handle(1).setDisabled(True)
        self.main_splitter.splitterMoved.connect(self._on_results_splitter_moved)

        root_layout.addWidget(self.main_splitter, stretch=1)
        root_layout.addWidget(self.results_toolbar_frame)
        root_layout.addWidget(self.status_bar_frame)

    def _build_results_toolbar(self) -> None:
        self.results_toolbar_frame = QtWidgets.QFrame()
        self.results_toolbar_frame.setObjectName("ResultsToolbarFrame")
        layout = QtWidgets.QHBoxLayout(self.results_toolbar_frame)
        layout.setContentsMargins(12, 4, 12, 4)
        layout.setSpacing(10)

        self.results_toolbar_title = QtWidgets.QLabel("Панель результатов")
        self.results_toolbar_title.setStyleSheet("font-weight: 600;")
        self.results_toolbar_hint = QtWidgets.QLabel("Меняйте высоту кнопками.")
        self.results_toolbar_hint.setObjectName("HintLabel")

        layout.addWidget(self.results_toolbar_title)
        layout.addWidget(self.results_toolbar_hint)

        self.results_size_buttons: dict[str, QtWidgets.QToolButton] = {}
        for preset, label in (
            ("compact", "Меньше"),
            ("balanced", "Средне"),
            ("large", "Больше"),
        ):
            button = QtWidgets.QToolButton()
            button.setText(label)
            button.setCheckable(True)
            button.setProperty("variant", "ghost")
            button.clicked.connect(lambda checked=False, key=preset: self._on_results_size_preset_changed(key))
            self.results_size_buttons[preset] = button
            layout.addWidget(button)

        layout.addStretch(1)

        self.results_toggle_button = QtWidgets.QPushButton("Скрыть панель")
        self.results_toggle_button.clicked.connect(lambda checked=False: self._on_toggle_results_panel())
        layout.addWidget(self.results_toggle_button)

    def _build_status_bar_widgets(self) -> None:
        self.status_bar_frame = QtWidgets.QFrame()
        self.status_bar_frame.setObjectName("StatusBarFrame")
        layout = QtWidgets.QHBoxLayout(self.status_bar_frame)
        layout.setContentsMargins(20, 8, 20, 8)
        layout.setSpacing(12)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedWidth(110)
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(False)

        self.status_badge = QtWidgets.QFrame()
        self.status_badge.setObjectName("StatusBadge")
        badge_layout = QtWidgets.QHBoxLayout(self.status_badge)
        badge_layout.setContentsMargins(10, 4, 10, 4)
        badge_layout.setSpacing(0)
        self.status_badge_text = QtWidgets.QLabel("Ожидание")
        self.status_badge_text.setStyleSheet("font-weight: 600;")
        badge_layout.addWidget(self.status_badge_text)

        self.status_text = QtWidgets.QLabel(self.state.status_message)
        self.file_text = QtWidgets.QLabel("Файл: не выбран")
        self.plugin_text = QtWidgets.QLabel("Плагин: не выбран")
        for label in (self.file_text, self.plugin_text):
            label.setObjectName("MutedValueLabel")

        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_badge)
        layout.addWidget(self.status_text, stretch=1)
        layout.addWidget(self.file_text)
        layout.addWidget(self.plugin_text)

    def _apply_initial_layout(self) -> None:
        self.top_splitter.setSizes([ui.CONTROL_PANEL_WIDTH, max(900, self.width() - ui.CONTROL_PANEL_WIDTH - 64)])
        self._set_results_preset_button(self._results_panel_preset)
        self._apply_results_panel_height()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if not self._results_panel_hidden and not self._results_panel_user_resized:
            QtCore.QTimer.singleShot(0, self._apply_results_panel_height)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._image_load_run_id += 1
        self._analysis_run_id += 1
        self._tone_timer.stop()
        self._reset_active_analysis_task()
        super().closeEvent(event)

    def _reset_active_analysis_task(self) -> None:
        self._analysis_task_id = None
        self._analysis_poll_in_flight = False
        self._analysis_poll_timer.stop()

    def _open_image_dialog(self) -> None:
        file_filter = (
            "Медицинские изображения и файлы без расширения ("
            + " ".join(f"*.{ext}" for ext in UPLOAD_FILE_EXTENSIONS)
            + " *);;Все файлы (*)"
        )
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Открыть снимок", "", file_filter)
        if not file_path:
            return

        self._image_load_run_id += 1
        run_id = self._image_load_run_id
        self._analysis_run_id += 1
        self._reset_active_analysis_task()
        self._loading_image = True
        self.state.error_message = None
        self.state.status_message = "Загрузка снимка."
        self._sync_view()

        worker = _TaskWorker(run_id, lambda: load_medical_image(file_path))
        self._start_worker(
            worker,
            on_finished=lambda finished_run_id, image: self._handle_image_loaded(finished_run_id, file_path, image),
            on_failed=self._handle_image_load_failed,
        )

    def _handle_image_loaded(self, run_id: int, file_path: str, image: MedicalImage) -> None:
        if run_id != self._image_load_run_id:
            return

        try:
            self._loading_image = False
            self._tone_timer.stop()
            self.state.image_path = file_path
            self.state.medical_image = image
            self.state.image_source = image.raw_bytes
            self.state.image_size = image.size
            self.state.preview_image_size = image.size
            self.state.image_kind = image.kind
            self.state.result = None
            self.state.error_message = None
            self.state.zoom_percent = 100
            self.state.brightness = 0
            self.state.contrast = 0
            self.state.rotation_quarter_turns = 0
            self.state.mirror_horizontal = False
            self.state.layer_visibility.clear()
            self.state.sync_layer_visibility()
            self._recompute_status()
            self._sync_view()
            self.image_viewer.reset_view()
        except Exception as error:
            self._loading_image = False
            self.state.error_message = f"Не удалось показать изображение: {error}"
            self.state.status = ScreenStatus.ERROR
            self.state.status_message = "Ошибка подготовки изображения."
            self._sync_view()

    def _handle_image_load_failed(self, run_id: int, message: str) -> None:
        if run_id != self._image_load_run_id:
            return

        self._loading_image = False
        self.state.error_message = self._short_error(message)
        self.state.status = ScreenStatus.ERROR
        self.state.status_message = "Ошибка чтения файла."
        self._sync_view()

    def _on_plugin_changed(self, plugin_id: str | None) -> None:
        self._analysis_run_id += 1
        self._reset_active_analysis_task()
        self.state.selected_plugin = plugin_id
        self.state.result = None
        self.state.sync_layer_visibility()
        self._recompute_status()
        self._sync_view()

    def _on_mode_changed(self, mode: AnalysisMode | None) -> None:
        self._analysis_run_id += 1
        self._reset_active_analysis_task()
        self.state.selected_mode = AnalysisMode.from_value(mode)
        self.state.result = None
        self.state.sync_layer_visibility()
        self._recompute_status()
        self._sync_view()

    def _on_brightness_input(self, value: float) -> None:
        self.state.brightness = value
        self._tone_timer.start()

    def _on_brightness_commit(self, value: float) -> None:
        self.state.brightness = value
        self._apply_tone_adjustments()

    def _on_contrast_input(self, value: float) -> None:
        self.state.contrast = value
        self._tone_timer.start()

    def _on_contrast_commit(self, value: float) -> None:
        self.state.contrast = value
        self._apply_tone_adjustments()

    def _apply_tone_adjustments(self) -> None:
        self.image_viewer.sync_tone_adjustments(self.state)
        self.control_panel.sync(self.state)

    def _on_zoom_in(self) -> None:
        if not self.state.has_image:
            return
        self.image_viewer.zoom_in_view()

    def _on_zoom_out(self) -> None:
        if not self.state.has_image:
            return
        self.image_viewer.zoom_out_view()

    def _on_zoom_changed(self, zoom_percent: int) -> None:
        self.state.zoom_percent = zoom_percent
        self.image_viewer.sync_status_hint(self.state)

    def _on_rotate_left(self) -> None:
        if not self.state.can_transform_image:
            return
        self.state.rotation_quarter_turns = (self.state.rotation_quarter_turns - 1) % 4
        self._sync_view()

    def _on_rotate_right(self) -> None:
        if not self.state.can_transform_image:
            return
        self.state.rotation_quarter_turns = (self.state.rotation_quarter_turns + 1) % 4
        self._sync_view()

    def _on_flip_horizontal(self) -> None:
        if not self.state.can_transform_image:
            return
        self.state.mirror_horizontal = not self.state.mirror_horizontal
        self._sync_view()

    def _on_reset_view(self) -> None:
        if not self.state.has_image:
            return
        self._tone_timer.stop()
        self.state.zoom_percent = 100
        self.state.brightness = 0
        self.state.contrast = 0
        self.state.rotation_quarter_turns = 0
        self.state.mirror_horizontal = False
        self._sync_view()
        self.image_viewer.reset_view()

    def _on_toggle_results_panel(self) -> None:
        self._results_panel_hidden = not self._results_panel_hidden
        self._sync_results_panel_controls()
        if self._results_panel_hidden:
            self._last_results_sizes = self.main_splitter.sizes()
            self.results_wrapper.hide()
            self._programmatic_splitter_change = True
            self.main_splitter.setSizes([1, 0])
            self._programmatic_splitter_change = False
        else:
            self.results_wrapper.show()
            if self._results_panel_user_resized and self._last_results_sizes is not None:
                self._programmatic_splitter_change = True
                self.main_splitter.setSizes(self._last_results_sizes)
                self._programmatic_splitter_change = False
            else:
                self._apply_results_panel_height()

    def _on_results_size_preset_changed(self, preset: str) -> None:
        if preset not in ui.RESULTS_PANEL_PRESETS:
            return

        self._results_panel_preset = preset
        self._results_panel_user_resized = False
        self._set_results_preset_button(preset)

        if self._results_panel_hidden:
            self._results_panel_hidden = False
            self.results_wrapper.show()

        self._apply_results_panel_height()
        self._sync_results_panel_controls()

    def _on_results_splitter_moved(self, *_: object) -> None:
        if self._programmatic_splitter_change or self._results_panel_hidden:
            return
        self._results_panel_user_resized = True

    def _apply_results_panel_height(self) -> None:
        if self._results_panel_hidden:
            return

        total_height = max(1, self.main_splitter.height())
        ratio = ui.RESULTS_PANEL_PRESETS.get(self._results_panel_preset, ui.DEFAULT_RESULTS_RATIO)
        target_results_height = int(round(total_height * ratio))
        max_results_height = max(ui.RESULTS_MIN_HEIGHT, total_height - ui.TOP_MIN_HEIGHT)
        target_results_height = max(ui.RESULTS_MIN_HEIGHT, min(target_results_height, max_results_height))
        top_height = max(ui.TOP_MIN_HEIGHT, total_height - target_results_height)

        self._programmatic_splitter_change = True
        self.main_splitter.setSizes([top_height, target_results_height])
        self._programmatic_splitter_change = False

    def _set_results_preset_button(self, preset: str) -> None:
        for key, button in self.results_size_buttons.items():
            is_active = key == preset
            button.setChecked(is_active)
            button.setProperty("variant", "accent" if is_active else "ghost")
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def _sync_results_panel_controls(self) -> None:
        self._set_results_preset_button(self._results_panel_preset)
        self.results_toggle_button.setText("Открыть панель" if self._results_panel_hidden else "Скрыть панель")
        self.results_toolbar_hint.setText(
            "Панель скрыта. Нажмите кнопку размера или откройте ее переключателем."
            if self._results_panel_hidden
            else "Меняйте высоту кнопками."
        )

    def _on_layer_changed(self, layer_key: str, value: bool) -> None:
        self.state.set_layer_visibility(layer_key, value)
        self._sync_view()

    def _on_original_only(self) -> None:
        self.state.show_only_original_layer()
        self._sync_view()

    def _on_show_all_layers(self) -> None:
        self.state.show_all_layers()
        self._sync_view()

    def _on_clear(self) -> None:
        self._image_load_run_id += 1
        self._analysis_run_id += 1
        self._reset_active_analysis_task()
        self._loading_image = False
        self._tone_timer.stop()
        self.state = AppState()
        self._sync_view()
        self.image_viewer.reset_view()

    def _on_analyze(self) -> None:
        if (
            not self.state.can_analyze
            or self.state.selected_mode is None
            or not self.state.image_path
            or not self.state.selected_plugin
        ):
            return

        self._analysis_run_id += 1
        run_id = self._analysis_run_id
        self._reset_active_analysis_task()
        self.state.status = ScreenStatus.ANALYZING
        self.state.status_message = "Идет анализ снимка."
        self.state.error_message = None
        self._sync_view()

        worker = _TaskWorker(
            run_id,
            lambda: self.api_client.create_analysis_task(
                file_name=Path(self.state.image_path or "upload").name,
                file_bytes=(
                    self.state.medical_image.raw_bytes
                    if self.state.medical_image is not None
                    else (self.state.image_source or b"")
                ),
                plugin_id=self.state.selected_plugin or "",
                mode=self.state.selected_mode or "",
            ),
        )
        self._start_worker(
            worker,
            on_finished=self._handle_analysis_task_created,
            on_failed=self._handle_analysis_failed,
        )

    def _handle_analysis_task_created(self, run_id: int, result: object) -> None:
        if run_id != self._analysis_run_id or not isinstance(result, AnalysisTaskSnapshot):
            return

        self._analysis_task_id = result.task_id
        self._analysis_poll_in_flight = False
        self._update_analysis_task_status(result)
        self._analysis_poll_timer.start()
        self._poll_active_analysis_task()

    def _poll_active_analysis_task(self) -> None:
        if self._analysis_task_id is None or self._analysis_poll_in_flight:
            return

        self._analysis_poll_in_flight = True
        run_id = self._analysis_run_id
        task_id = self._analysis_task_id
        worker = _TaskWorker(run_id, lambda: self.api_client.get_analysis_task(task_id))
        self._start_worker(
            worker,
            on_finished=self._handle_analysis_task_polled,
            on_failed=self._handle_analysis_failed,
        )

    def _handle_analysis_task_polled(self, run_id: int, result: object) -> None:
        if run_id != self._analysis_run_id or not isinstance(result, AnalysisTaskSnapshot):
            return
        if self._analysis_task_id != result.task_id:
            return
        self._analysis_poll_in_flight = False

        if result.status in {AnalysisTaskState.PENDING, AnalysisTaskState.RUNNING}:
            self._update_analysis_task_status(result)
            return

        if result.status is AnalysisTaskState.FAILED:
            self._analysis_poll_timer.stop()
            self._analysis_task_id = None
            self.state.result = None
            self.state.error_message = result.error or "Не удалось выполнить задачу анализа."
            self.state.status = ScreenStatus.ERROR
            self.state.status_message = "Задача анализа завершилась с ошибкой."
            self._sync_view()
            return

        self._analysis_poll_timer.stop()
        self._fetch_analysis_task_result(result.task_id)

    def _fetch_analysis_task_result(self, task_id: str) -> None:
        run_id = self._analysis_run_id
        worker = _TaskWorker(run_id, lambda: self.api_client.get_analysis_task_result(task_id))
        self._start_worker(
            worker,
            on_finished=self._handle_analysis_completed,
            on_failed=self._handle_analysis_failed,
        )

    def _handle_analysis_completed(self, run_id: int, result: object) -> None:
        if run_id != self._analysis_run_id or not isinstance(result, AnalysisResult):
            return
        self._reset_active_analysis_task()
        self._apply_analysis_result(result)
        self._sync_view()

    def _handle_analysis_failed(self, run_id: int, message: str) -> None:
        if run_id != self._analysis_run_id:
            return
        self._reset_active_analysis_task()
        self.state.result = None
        self.state.error_message = self._short_error(message)
        self.state.status = ScreenStatus.ERROR
        self.state.status_message = "Ошибка анализа."
        self._sync_view()

    def _update_analysis_task_status(self, task: AnalysisTaskSnapshot) -> None:
        self.state.status = ScreenStatus.ANALYZING
        if task.status is AnalysisTaskState.PENDING:
            self.state.status_message = "Задача анализа поставлена в очередь."
        else:
            self.state.status_message = "Идет анализ снимка."
        self._sync_view()

    def _apply_analysis_result(self, result: AnalysisResult) -> None:
        if result.error:
            self.state.result = None
            self.state.error_message = result.error
            self.state.status = ScreenStatus.ERROR
            self.state.status_message = "Ошибка анализа."
            return

        self.state.error_message = None
        self.state.result = result
        self.state.sync_layer_visibility()
        self.state.status = ScreenStatus.RESULT_READY
        self.state.status_message = "Анализ завершен."

    def _recompute_status(self) -> None:
        if self.state.error_message:
            self.state.status = ScreenStatus.ERROR
            self.state.status_message = "Возникла ошибка."
            return

        if self.state.result is not None:
            self.state.status = ScreenStatus.RESULT_READY
            self.state.status_message = "Анализ завершен."
            return

        if self.state.image_path and self.state.selected_plugin and self.state.selected_mode is not None:
            self.state.status = ScreenStatus.READY_TO_ANALYZE
            self.state.status_message = "Можно запускать анализ."
            return

        if self.state.image_path:
            self.state.status = ScreenStatus.IMAGE_LOADED
            self.state.status_message = "Изображение загружено. Выберите плагин и режим."
            return

        self.state.status = ScreenStatus.IDLE
        self.state.status_message = "Загрузите изображение и выберите параметры анализа."

    def _sync_view(self) -> None:
        self.state.sync_layer_visibility()
        self.control_panel.sync(self.state)
        self.image_viewer.sync(self.state)
        self.results_tabs.sync(self.state)

        self.progress_bar.setVisible(self._loading_image or self.state.status == ScreenStatus.ANALYZING)
        self.status_text.setText(self._current_status_text())
        self.file_text.setText(
            f"Файл: {Path(self.state.image_path).name}" if self.state.image_path else "Файл: не выбран"
        )

        plugin_label = "не выбран"
        if self.state.selected_plugin:
            for plugin in self.plugins:
                if plugin.plugin_id == self.state.selected_plugin:
                    plugin_label = plugin.display_name
                    break
            else:
                plugin_label = self.state.selected_plugin
        self.plugin_text.setText(f"Плагин: {plugin_label}")

        self._sync_status_badge()
        self._sync_results_panel_controls()

    def _current_status_text(self) -> str:
        if self._loading_image:
            return "Идет загрузка и подготовка снимка."
        return self.state.status_message

    def _sync_status_badge(self) -> None:
        if self._loading_image:
            self._set_status_badge("Загрузка", "#dbeafe", "#1e3a8a")
            return

        if self.state.status == ScreenStatus.ANALYZING:
            self._set_status_badge("Анализ", "#dbeafe", "#1e3a8a")
        elif self.state.status == ScreenStatus.RESULT_READY:
            self._set_status_badge("Готово", "#dcfce7", "#166534")
        elif self.state.status == ScreenStatus.ERROR:
            self._set_status_badge("Ошибка", "#fee2e2", "#b91c1c")
        elif self.state.status == ScreenStatus.READY_TO_ANALYZE:
            self._set_status_badge("Готов к запуску", "#fef3c7", "#92400e")
        elif self.state.status == ScreenStatus.IMAGE_LOADED:
            self._set_status_badge("Снимок загружен", "#e2e8f0", "#0f172a")
        else:
            self._set_status_badge("Ожидание", "#e2e8f0", "#0f172a")

    def _set_status_badge(self, text: str, background: str, foreground: str) -> None:
        self.status_badge_text.setText(text)
        self.status_badge.setStyleSheet(
            f"QFrame#StatusBadge {{ background: {background}; border: none; border-radius: 999px; }}"
            f"QFrame#StatusBadge QLabel {{ color: {foreground}; }}"
        )

    def _start_worker(
        self,
        worker: _TaskWorker,
        *,
        on_finished: Callable[[int, object], None],
        on_failed: Callable[[int, str], None],
    ) -> None:
        self._active_workers.add(worker)

        def finish_and_cleanup(run_id: int, result: object) -> None:
            try:
                on_finished(run_id, result)
            finally:
                self._active_workers.discard(worker)

        def fail_and_cleanup(run_id: int, message: str) -> None:
            try:
                on_failed(run_id, message)
            finally:
                self._active_workers.discard(worker)

        worker.signals.finished.connect(finish_and_cleanup, QtCore.Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(fail_and_cleanup, QtCore.Qt.ConnectionType.QueuedConnection)
        self.thread_pool.start(worker)

    @staticmethod
    def _short_error(message: str) -> str:
        if not message:
            return "Неизвестная ошибка."
        return message.strip().splitlines()[0] or "Неизвестная ошибка."

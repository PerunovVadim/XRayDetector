"""Просмотрщик изображений"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from lmmed.app.state import AppState, ORIGINAL_LAYER_KEY
from lmmed.app.ui_qt import ui_settings as ui
from lmmed.app.ui_qt.image_adapter import adjust_display_array, medical_image_to_display_array, transform_display_array
from lmmed.core.models import LineOverlay, PointOverlay, PolylineOverlay, TextOverlay
from lmmed.core.services.image_geometry import transform_point


pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)


class ImageViewer(QtWidgets.QFrame):
    def __init__(
        self,
        *,
        on_zoom_in: Callable[[], None],
        on_zoom_out: Callable[[], None],
        on_rotate_left: Callable[[], None],
        on_rotate_right: Callable[[], None],
        on_flip_horizontal: Callable[[], None],
        on_reset_view: Callable[[], None],
        on_zoom_changed: Callable[[int], None],
    ) -> None:
        super().__init__()
        self.setObjectName("ViewerRootFrame")

        self._on_zoom_changed = on_zoom_changed
        self._raw_display_array: np.ndarray | None = None
        self._transformed_base_array: np.ndarray | None = None
        self._image_signature: tuple[object, ...] | None = None
        self._tone_signature: tuple[object, ...] | None = None
        self._scene_size: tuple[int, int] | None = None
        self._base_view_range: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._overlay_items: list[object] = []
        self._suspend_zoom_events = False

        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(8)

        root_layout.addLayout(
            self._build_toolbar(
                on_zoom_in=on_zoom_in,
                on_zoom_out=on_zoom_out,
                on_rotate_left=on_rotate_left,
                on_rotate_right=on_rotate_right,
                on_flip_horizontal=on_flip_horizontal,
                on_reset_view=on_reset_view,
            )
        )

        self.surface_frame = QtWidgets.QFrame()
        self.surface_frame.setObjectName("ViewerSurfaceFrame")
        surface_layout = QtWidgets.QVBoxLayout(self.surface_frame)
        surface_layout.setContentsMargins(10, 10, 10, 10)
        surface_layout.setSpacing(0)

        self.stack = QtWidgets.QStackedWidget()
        self.placeholder = QtWidgets.QLabel("Изображение не загружено")
        self.placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setStyleSheet("font-size: 14pt; color: #94a3b8; font-weight: 500;")

        self.graphics_widget = pg.GraphicsLayoutWidget()
        self.graphics_widget.setBackground(ui.VIEWER_SURFACE_BG_COLOR)
        self.view_box = self.graphics_widget.addViewBox(lockAspect=True, enableMenu=False)
        self.view_box.setMouseEnabled(x=True, y=True)
        self.view_box.setDefaultPadding(0.0)
        self.view_box.invertY(True)
        self.view_box.sigRangeChanged.connect(self._handle_range_changed)
        self.image_item = pg.ImageItem()
        self.view_box.addItem(self.image_item)

        self.stack.addWidget(self.placeholder)
        self.stack.addWidget(self.graphics_widget)
        surface_layout.addWidget(self.stack)
        root_layout.addWidget(self.surface_frame, stretch=1)

    def _build_toolbar(
        self,
        *,
        on_zoom_in: Callable[[], None],
        on_zoom_out: Callable[[], None],
        on_rotate_left: Callable[[], None],
        on_rotate_right: Callable[[], None],
        on_flip_horizontal: Callable[[], None],
        on_reset_view: Callable[[], None],
    ) -> QtWidgets.QHBoxLayout:
        layout = QtWidgets.QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        title = QtWidgets.QLabel("Просмотр изображения")
        title.setStyleSheet("font-size: 14pt; font-weight: 600;")

        self.status_hint = QtWidgets.QLabel("Масштаб: -")
        self.status_hint.setObjectName("HintLabel")

        self.zoom_in_button = self._tool_button("+", "Увеличить", on_zoom_in)
        self.zoom_out_button = self._tool_button("-", "Уменьшить", on_zoom_out)
        self.rotate_left_button = self._tool_button("↺", "Повернуть влево", on_rotate_left)
        self.rotate_right_button = self._tool_button("↻", "Повернуть вправо", on_rotate_right)
        self.flip_button = self._tool_button("⇋", "Отзеркалить по горизонтали", on_flip_horizontal)
        self.reset_button = QtWidgets.QPushButton("Сбросить все")
        self.reset_button.clicked.connect(lambda checked=False: on_reset_view())

        layout.addWidget(title)
        layout.addStretch(1)
        layout.addWidget(self.status_hint)
        layout.addWidget(self.zoom_in_button)
        layout.addWidget(self.zoom_out_button)
        layout.addWidget(self.rotate_left_button)
        layout.addWidget(self.rotate_right_button)
        layout.addWidget(self.flip_button)
        layout.addWidget(self.reset_button)
        return layout

    def _tool_button(self, text: str, tooltip: str, callback: Callable[[], None]) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.clicked.connect(lambda checked=False: callback())
        return button

    def sync(self, state: AppState) -> None:
        has_image = state.medical_image is not None
        is_original_visible = state.is_layer_visible(ORIGINAL_LAYER_KEY, True)
        can_transform = has_image and state.can_transform_image

        self.rotate_left_button.setEnabled(can_transform)
        self.rotate_right_button.setEnabled(can_transform)
        self.flip_button.setEnabled(can_transform)
        self.flip_button.setProperty("variant", "accent" if state.mirror_horizontal else "")
        self.flip_button.style().unpolish(self.flip_button)
        self.flip_button.style().polish(self.flip_button)
        self.reset_button.setEnabled(has_image)

        if not has_image:
            self.stack.setCurrentWidget(self.placeholder)
            self.image_item.clear()
            self._clear_overlays()
            self._raw_display_array = None
            self._transformed_base_array = None
            self._image_signature = None
            self._tone_signature = None
            self._scene_size = None
            self._base_view_range = None
            self._sync_zoom_buttons(None)
            self.sync_status_hint(state)
            return

        self.stack.setCurrentWidget(self.graphics_widget)
        self._ensure_image_base(state)
        self._apply_tone_adjustments(state, original_visible=is_original_visible)
        self._sync_overlays(state)
        self.image_item.setOpacity(1.0 if is_original_visible else 0.0)
        self._sync_zoom_buttons(state.zoom_percent)
        self.sync_status_hint(state)

    def sync_tone_adjustments(self, state: AppState) -> None:
        if state.medical_image is None:
            return
        self._ensure_image_base(state)
        self._apply_tone_adjustments(state, original_visible=state.is_layer_visible(ORIGINAL_LAYER_KEY, True))
        self.sync_status_hint(state)

    def zoom_in_view(self) -> None:
        current_zoom = self._current_zoom_percent()
        if self._scene_size is None or current_zoom is None or current_zoom >= ui.MAX_IMAGE_ZOOM_PERCENT:
            return
        self.view_box.scaleBy((1 / 1.15, 1 / 1.15))
        self._emit_zoom_from_view()

    def zoom_out_view(self) -> None:
        current_zoom = self._current_zoom_percent()
        if self._scene_size is None or current_zoom is None or current_zoom <= ui.MIN_IMAGE_ZOOM_PERCENT:
            return
        self.view_box.scaleBy((1.15, 1.15))
        self._emit_zoom_from_view()

    def reset_view(self) -> None:
        if self._scene_size is None:
            return
        width, height = self._scene_size
        self._suspend_zoom_events = True
        self.view_box.setRange(xRange=(0, width), yRange=(0, height), padding=0.0)
        self._suspend_zoom_events = False
        self._store_base_view_range()
        self._apply_view_limits()
        self._emit_zoom_from_view()

    def sync_status_hint(self, state: AppState) -> None:
        if self._scene_size is None:
            self.status_hint.setText("Масштаб: -")
            self.status_hint.setStyleSheet("color: #94a3b8;")
            return
        width, height = self._scene_size
        self.status_hint.setText(f"Масштаб: {state.zoom_percent}% • {width}x{height}")
        self.status_hint.setStyleSheet("color: #475569;")

    def _ensure_image_base(self, state: AppState) -> None:
        image = state.medical_image
        if image is None:
            return

        image_signature = (
            state.image_path,
            state.rotation_quarter_turns % 4,
            state.mirror_horizontal,
            image.size.width if image.size is not None else 0,
            image.size.height if image.size is not None else 0,
        )
        if self._image_signature == image_signature and self._transformed_base_array is not None:
            return

        if self._raw_display_array is None or self._image_signature is None or self._image_signature[0] != state.image_path:
            self._raw_display_array = medical_image_to_display_array(image)

        self._transformed_base_array = transform_display_array(
            self._raw_display_array,
            state.rotation_quarter_turns,
            state.mirror_horizontal,
        )
        self._scene_size = self._resolve_scene_size(self._transformed_base_array)
        self._base_view_range = None
        self._tone_signature = None
        self._image_signature = image_signature
        self._render_base_image()

    def _apply_tone_adjustments(self, state: AppState, *, original_visible: bool) -> None:
        if self._transformed_base_array is None:
            return

        tone_signature = (
            state.brightness,
            state.contrast,
            original_visible,
            self._image_signature,
        )
        if self._tone_signature == tone_signature:
            return

        if original_visible:
            display_array = adjust_display_array(self._transformed_base_array, state.brightness, state.contrast)
        else:
            shape = self._transformed_base_array.shape
            display_array = np.zeros(shape, dtype=np.uint8)

        self.image_item.setImage(display_array, autoLevels=False)
        self._tone_signature = tone_signature

    def _render_base_image(self) -> None:
        if self._transformed_base_array is None or self._scene_size is None:
            return
        self.image_item.setImage(self._transformed_base_array, autoLevels=False)
        width, height = self._scene_size
        self.image_item.setRect(QtCore.QRectF(0, 0, width, height))
        self._clear_view_limits()
        self.reset_view()

    def _sync_overlays(self, state: AppState) -> None:
        self._clear_overlays()
        if state.image_size is None:
            return

        active_mode = state.active_mode
        if state.result is not None and active_mode is not None:
            for layer in state.result.layers_for_mode(active_mode):
                if not state.is_layer_visible(layer.key, layer.visible_by_default):
                    continue
                for primitive in layer.primitives:
                    item = self._build_overlay_item(
                        primitive,
                        state.image_size.width,
                        state.image_size.height,
                        state.rotation_quarter_turns,
                        state.mirror_horizontal,
                    )
                    if item is None:
                        continue
                    self.view_box.addItem(item)
                    self._overlay_items.append(item)

    def _build_overlay_item(
        self,
        primitive: object,
        width: int,
        height: int,
        quarter_turns: int,
        mirror_horizontal: bool,
    ) -> object | None:
        if isinstance(primitive, PointOverlay):
            x, y = transform_point(primitive.x, primitive.y, width, height, quarter_turns, mirror_horizontal)
            item = pg.ScatterPlotItem(
                x=[x],
                y=[y],
                size=max(primitive.radius * 2.0, 2.0),
                pen=_mk_pen(primitive.color, primitive.stroke_width),
                brush=pg.mkBrush(primitive.fill_color or primitive.color),
                pxMode=False,
            )
            return item

        if isinstance(primitive, LineOverlay):
            start = transform_point(primitive.x1, primitive.y1, width, height, quarter_turns, mirror_horizontal)
            end = transform_point(primitive.x2, primitive.y2, width, height, quarter_turns, mirror_horizontal)
            return pg.PlotDataItem(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                pen=_mk_pen(primitive.color, primitive.stroke_width, primitive.dash_pattern),
                connect="all",
            )

        if isinstance(primitive, PolylineOverlay):
            points = [
                transform_point(x, y, width, height, quarter_turns, mirror_horizontal)
                for x, y in primitive.points
            ]
            return pg.PlotDataItem(
                x=[point[0] for point in points],
                y=[point[1] for point in points],
                pen=_mk_pen(primitive.color, primitive.stroke_width, primitive.dash_pattern),
                connect="all",
            )

        if isinstance(primitive, TextOverlay):
            x, y = transform_point(primitive.x, primitive.y, width, height, quarter_turns, mirror_horizontal)
            item = pg.TextItem(text=primitive.text, color=primitive.color)
            item.setPos(x, y)
            font = QtGui.QFont("Segoe UI", max(8, int(round(primitive.font_size))))
            font.setWeight(QtGui.QFont.Weight.DemiBold)
            item.textItem.setFont(font)
            return item

        return None

    def _clear_overlays(self) -> None:
        for item in self._overlay_items:
            self.view_box.removeItem(item)
        self._overlay_items.clear()

    def _handle_range_changed(self, *_: object) -> None:
        if self._suspend_zoom_events:
            return
        self._emit_zoom_from_view()

    def _emit_zoom_from_view(self) -> None:
        if self._scene_size is None:
            return
        zoom_percent = self._current_zoom_percent()
        if zoom_percent is None:
            return
        self._sync_zoom_buttons(zoom_percent)
        self._on_zoom_changed(zoom_percent)

    def _apply_view_limits(self) -> None:
        if self._scene_size is None:
            return

        if self._base_view_range is None:
            return

        base_x_range, base_y_range = self._base_view_range
        base_width = abs(base_x_range[1] - base_x_range[0])
        base_height = abs(base_y_range[1] - base_y_range[0])
        zoom_factor = ui.MAX_IMAGE_ZOOM_PERCENT / 100.0
        self.view_box.setLimits(
            xMin=base_x_range[0],
            xMax=base_x_range[1],
            yMin=base_y_range[0],
            yMax=base_y_range[1],
            minXRange=base_width / zoom_factor,
            maxXRange=base_width,
            minYRange=base_height / zoom_factor,
            maxYRange=base_height,
        )

    def _current_zoom_percent(self) -> int | None:
        if self._scene_size is None or self._base_view_range is None:
            return None
        base_x_range, _ = self._base_view_range
        base_width = abs(base_x_range[1] - base_x_range[0])
        x_range, _ = self.view_box.viewRange()
        visible_width = abs(x_range[1] - x_range[0])
        if visible_width <= 0:
            return None
        zoom_percent = int(round((base_width / visible_width) * 100))
        return max(ui.MIN_IMAGE_ZOOM_PERCENT, min(ui.MAX_IMAGE_ZOOM_PERCENT, zoom_percent))

    def _sync_zoom_buttons(self, zoom_percent: int | None) -> None:
        if zoom_percent is None:
            self.zoom_in_button.setEnabled(False)
            self.zoom_out_button.setEnabled(False)
            return

        self.zoom_in_button.setEnabled(zoom_percent < ui.MAX_IMAGE_ZOOM_PERCENT)
        self.zoom_out_button.setEnabled(zoom_percent > ui.MIN_IMAGE_ZOOM_PERCENT)

    def _store_base_view_range(self) -> None:
        x_range, y_range = self.view_box.viewRange()
        self._base_view_range = (
            (float(x_range[0]), float(x_range[1])),
            (float(y_range[0]), float(y_range[1])),
        )

    def _clear_view_limits(self) -> None:
        self.view_box.setLimits(
            xMin=None,
            xMax=None,
            yMin=None,
            yMax=None,
            minXRange=None,
            maxXRange=None,
            minYRange=None,
            maxYRange=None,
        )

    def _resolve_scene_size(self, array: np.ndarray) -> tuple[int, int]:
        if array.ndim == 2:
            height, width = array.shape
        else:
            height, width = array.shape[:2]
        return int(width), int(height)


def _mk_pen(color: str, width: float, dash_pattern: tuple[float, ...] = ()) -> QtGui.QPen:
    pen = pg.mkPen(color=color, width=width)
    if dash_pattern:
        pen.setStyle(QtCore.Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([float(value) for value in dash_pattern])
    return pen

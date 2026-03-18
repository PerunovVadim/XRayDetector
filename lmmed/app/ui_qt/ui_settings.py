"""Визуальные настройки настольного интерфейса."""

from __future__ import annotations

APP_TITLE = "LMMed"
WINDOW_MIN_WIDTH = 1200
WINDOW_MIN_HEIGHT = 900
WINDOW_DEFAULT_WIDTH = 1540
WINDOW_DEFAULT_HEIGHT = 1000

LAYOUT_MARGIN = 12
LAYOUT_SPACING = 12
TOP_ZONE_SPACING = 12

CONTROL_PANEL_WIDTH = 360
CONTROL_PANEL_MIN_WIDTH = 320
CONTROL_PANEL_MAX_WIDTH = 460

RESULTS_MIN_HEIGHT = 180
TOP_MIN_HEIGHT = 320
DEFAULT_RESULTS_PRESET = "compact"
DEFAULT_RESULTS_RATIO = 0.22
RESULTS_PANEL_PRESETS = {
    "compact": 0.22,
    "balanced": 0.32,
    "large": 0.42,
}

TONE_UPDATE_INTERVAL_MS = 48
MIN_IMAGE_ZOOM_PERCENT = 100
MAX_IMAGE_ZOOM_PERCENT = 600

APP_BG_COLOR = "#dfe7ee"
LAYOUT_BG_COLOR = "#cfd8e3"
SURFACE_BG_COLOR = "#ffffff"
PANEL_BG_COLOR = "#f7fafc"
PANEL_ALT_BG_COLOR = "#eef3f8"
SURFACE_BORDER_COLOR = "#d6dee7"
TEXT_PRIMARY = "#0f172a"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748b"
ACCENT_BLUE = "#1d4ed8"
ACCENT_BLUE_BG = "#dbeafe"
ACCENT_GREEN = "#166534"
ACCENT_GREEN_BG = "#dcfce7"
ACCENT_RED = "#b91c1c"
ACCENT_RED_BG = "#fee2e2"
ACCENT_AMBER = "#92400e"
ACCENT_AMBER_BG = "#fef3c7"
VIEWER_BG_COLOR = "#f8fafc"
VIEWER_SURFACE_BG_COLOR = "#eef2f7"


def build_stylesheet() -> str:
    return f"""
    QWidget {{
        color: {TEXT_PRIMARY};
        font-family: "Segoe UI";
        font-size: 10pt;
    }}

    QMainWindow {{
        background: {APP_BG_COLOR};
    }}

    QWidget#AppRoot {{
        background: {LAYOUT_BG_COLOR};
    }}

    QFrame#SurfaceCard,
    QFrame#PanelCard,
    QFrame#StatusBarFrame,
    QFrame#ResultsContainer,
    QFrame#ResultsToolbarFrame,
    QFrame#ViewerSurfaceFrame,
    QFrame#ScrollViewport {{
        background: {SURFACE_BG_COLOR};
        border: 1px solid {SURFACE_BORDER_COLOR};
        border-radius: 16px;
    }}

    QFrame#PanelCard {{
        background: {PANEL_BG_COLOR};
    }}

    QFrame#ResultsToolbarFrame {{
        background: {PANEL_BG_COLOR};
        border-radius: 999px;
    }}

    QFrame#ViewerRootFrame {{
        background: {SURFACE_BG_COLOR};
        border: 1px solid {SURFACE_BORDER_COLOR};
        border-radius: 16px;
    }}

    QFrame#ViewerSurfaceFrame {{
        background: {VIEWER_SURFACE_BG_COLOR};
    }}

    QFrame#StatusBadge {{
        border-radius: 999px;
        padding: 4px 10px;
        font-weight: 600;
    }}

    QLabel#SectionLabel {{
        color: {TEXT_MUTED};
        font-size: 9pt;
        font-weight: 600;
        text-transform: uppercase;
    }}

    QLabel#HintLabel {{
        color: {TEXT_MUTED};
    }}

    QLabel#MutedValueLabel {{
        color: {TEXT_SECONDARY};
    }}

    QPushButton,
    QToolButton {{
        min-height: 32px;
        padding: 6px 12px;
        border-radius: 10px;
        border: 1px solid {SURFACE_BORDER_COLOR};
        background: {SURFACE_BG_COLOR};
    }}

    QPushButton:hover,
    QToolButton:hover {{
        border-color: #b8c5d5;
    }}

    QPushButton[variant="primary"],
    QToolButton[variant="primary"] {{
        background: {ACCENT_BLUE};
        color: white;
        border-color: {ACCENT_BLUE};
    }}

    QPushButton[variant="accent"],
    QToolButton[variant="accent"] {{
        background: #e8eef7;
        color: {TEXT_PRIMARY};
        border-color: #c7d3e2;
    }}

    QPushButton[variant="ghost"],
    QToolButton[variant="ghost"] {{
        background: {SURFACE_BG_COLOR};
        color: {TEXT_PRIMARY};
    }}

    QComboBox,
    QSlider,
    QTabWidget::pane,
    QScrollArea,
    QListWidget {{
        background: {SURFACE_BG_COLOR};
    }}

    QComboBox {{
        min-height: 38px;
        padding: 4px 12px;
        border: 1px solid {SURFACE_BORDER_COLOR};
        border-radius: 12px;
        background: white;
    }}

    QComboBox QAbstractItemView,
    QListView,
    QAbstractItemView {{
        background: white;
        color: {TEXT_PRIMARY};
        border: 1px solid {SURFACE_BORDER_COLOR};
        selection-background-color: {ACCENT_BLUE_BG};
        selection-color: {TEXT_PRIMARY};
        outline: 0;
    }}

    QComboBox QAbstractItemView::item,
    QListView::item,
    QAbstractItemView::item {{
        min-height: 28px;
        padding: 4px 8px;
    }}

    QComboBox::drop-down {{
        width: 28px;
        border: none;
    }}

    QPushButton:disabled,
    QToolButton:disabled,
    QComboBox:disabled,
    QSlider:disabled {{
        color: #94a3b8;
        background: #f8fafc;
        border-color: #e2e8f0;
    }}

    QSlider::groove:horizontal {{
        height: 6px;
        border-radius: 3px;
        background: #d7e0ea;
    }}

    QSlider::handle:horizontal {{
        width: 18px;
        margin: -7px 0;
        border-radius: 9px;
        background: {ACCENT_BLUE};
    }}

    QCheckBox {{
        spacing: 10px;
    }}

    QTabWidget::pane {{
        border: none;
    }}

    QTabBar::tab {{
        padding: 8px 14px;
        margin-right: 6px;
        background: transparent;
        color: {TEXT_SECONDARY};
        border-bottom: 2px solid transparent;
    }}

    QTabBar::tab:selected {{
        color: {TEXT_PRIMARY};
        border-bottom-color: {ACCENT_BLUE};
        font-weight: 600;
    }}

    QProgressBar {{
        min-height: 10px;
        border-radius: 5px;
        background: #e6edf5;
        text-align: center;
    }}

    QProgressBar::chunk {{
        border-radius: 5px;
        background: {ACCENT_BLUE};
    }}

    QSplitter::handle {{
        background: #d2dbe6;
    }}

    QSplitter::handle:horizontal {{
        width: 8px;
    }}

    QSplitter::handle:vertical {{
        height: 8px;
    }}
    """

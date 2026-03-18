"""Нижние вкладки результатов"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6 import QtCore, QtWidgets

from lmmed.app.state import AppState, ScreenStatus
from lmmed.app.ui_qt import ui_settings as ui
from lmmed.core.models import AnalysisMode, NoticeSeverity


class _ScrollColumn(QtWidgets.QScrollArea):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ResultsScrollArea")
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setObjectName("ResultsScrollViewport")
        self.viewport_widget = QtWidgets.QWidget()
        self.viewport_widget.setObjectName("ResultsScrollContent")
        self.viewport_layout = QtWidgets.QVBoxLayout(self.viewport_widget)
        self.viewport_layout.setContentsMargins(16, 16, 16, 16)
        self.viewport_layout.setSpacing(10)
        self.viewport_layout.addStretch(1)
        self.setStyleSheet(
            f"""
            QScrollArea#ResultsScrollArea {{
                background: {ui.SURFACE_BG_COLOR};
                border: none;
            }}
            QWidget#ResultsScrollViewport,
            QWidget#ResultsScrollContent {{
                background: {ui.SURFACE_BG_COLOR};
            }}
            """
        )
        self.setWidget(self.viewport_widget)

    def set_items(self, items: Iterable[QtWidgets.QWidget]) -> None:
        while self.viewport_layout.count():
            item = self.viewport_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)

        for widget in items:
            self.viewport_layout.addWidget(widget)
        self.viewport_layout.addStretch(1)


class ResultsTabs(QtWidgets.QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ResultsContainer")
        self._content_signature: tuple[object, ...] | None = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.tabs = QtWidgets.QTabWidget()
        self.summary_content = _ScrollColumn()
        self.metrics_content = _ScrollColumn()
        self.explanation_content = _ScrollColumn()
        self.warnings_content = _ScrollColumn()

        self.tabs.addTab(self.summary_content, "Итог")
        self.tabs.addTab(self.metrics_content, "Метрики")
        self.tabs.addTab(self.explanation_content, "Объяснение")
        self.tabs.addTab(self.warnings_content, "Замечания")

        layout.addWidget(self.tabs)

    def sync(self, state: AppState) -> None:
        content_signature = self._build_content_signature(state)
        if content_signature == self._content_signature:
            return

        self.summary_content.set_items(self._build_summary(state))
        self.metrics_content.set_items(self._build_metrics(state))
        self.explanation_content.set_items(self._build_explanation(state))
        self.warnings_content.set_items(self._build_notices(state))
        self._content_signature = content_signature

    def _build_content_signature(self, state: AppState) -> tuple[object, ...]:
        return (
            state.status,
            state.status_message,
            state.error_message,
            state.active_mode,
            id(state.result),
        )

    def _message_card(
        self,
        title: str,
        message: str,
        *,
        bg_color: str = "#eef2f7",
        icon_text: str = "i",
    ) -> QtWidgets.QFrame:
        card = self._card(bg_color=bg_color)
        layout = QtWidgets.QHBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        icon = QtWidgets.QLabel(icon_text)
        icon.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        icon.setFixedSize(28, 28)
        icon.setStyleSheet(
            "background: rgba(255,255,255,0.85); border-radius: 14px; font-weight: 700; color: #334155;"
        )

        text_layout = QtWidgets.QVBoxLayout()
        text_layout.setSpacing(4)
        title_label = QtWidgets.QLabel(title)
        title_label.setStyleSheet("font-weight: 600;")
        title_label.setWordWrap(True)
        message_label = QtWidgets.QLabel(message)
        message_label.setWordWrap(True)
        message_label.setStyleSheet("color: #475569;")
        text_layout.addWidget(title_label)
        text_layout.addWidget(message_label)

        layout.addWidget(icon, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        layout.addLayout(text_layout, 1)
        return card

    def _build_summary(self, state: AppState) -> list[QtWidgets.QWidget]:
        if state.status == ScreenStatus.ANALYZING:
            return [
                self._message_card(
                    "Анализ выполняется",
                    "Система обрабатывает снимок и готовит итоговые расчеты.",
                    bg_color="#dbeafe",
                    icon_text="…",
                )
            ]

        if state.status == ScreenStatus.ERROR:
            return [
                self._message_card(
                    "Ошибка анализа",
                    state.error_message or "Произошла ошибка анализа.",
                    bg_color="#fee2e2",
                    icon_text="!",
                )
            ]

        if not state.result:
            return [
                self._message_card(
                    "Результат пока отсутствует",
                    "После запуска анализа здесь появится итоговое заключение, классификация и уровень уверенности модели.",
                )
            ]

        classification = state.result.classification
        confidence = classification.confidence if classification is not None else state.result.confidence
        label = classification.label if classification is not None else "Классификация недоступна"

        card = self._card()
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)

        header = QtWidgets.QLabel("Итоговое заключение")
        header.setStyleSheet("color: #64748b;")
        diagnosis = QtWidgets.QLabel(state.result.diagnosis or label)
        diagnosis.setStyleSheet("font-size: 18pt; font-weight: 600;")
        diagnosis.setWordWrap(True)
        classification_label = QtWidgets.QLabel(f"Классификация: {label}")
        confidence_label = QtWidgets.QLabel(f"Уверенность модели: {confidence:.0%}")
        progress = QtWidgets.QProgressBar()
        progress.setRange(0, 100)
        progress.setValue(int(round(confidence * 100)))
        progress.setTextVisible(False)
        progress.setStyleSheet(
            f"QProgressBar::chunk {{ background: {self._classification_color(classification)}; border-radius: 5px; }}"
        )

        layout.addWidget(header)
        layout.addWidget(diagnosis)
        layout.addWidget(classification_label)
        layout.addWidget(confidence_label)
        layout.addWidget(progress)

        if state.result.summary:
            summary = QtWidgets.QLabel(state.result.summary)
            summary.setWordWrap(True)
            summary.setStyleSheet("color: #475569;")
            layout.addWidget(summary)

        if classification is not None and classification.summary:
            summary = QtWidgets.QLabel(classification.summary)
            summary.setWordWrap(True)
            summary.setStyleSheet("color: #475569;")
            layout.addWidget(summary)

        mode_label = QtWidgets.QLabel(f"Режим анализа: {state.selected_mode_label}")
        mode_label.setStyleSheet("color: #475569;")
        status_label = QtWidgets.QLabel(f"Статус: {state.status_message}")
        status_label.setStyleSheet("color: #475569;")
        layout.addWidget(mode_label)
        layout.addWidget(status_label)
        return [card]

    def _build_metrics(self, state: AppState) -> list[QtWidgets.QWidget]:
        if not state.result:
            return [
                self._message_card(
                    "Метрики появятся после анализа",
                    "Плагин вернет вычисленные параметры, углы, расстояния и комментарии по ним.",
                )
            ]

        active_mode = state.active_mode
        if active_mode is None:
            return [
                self._message_card(
                    "Режим анализа не выбран",
                    "Выберите корректный режим анализа, чтобы показать метрики.",
                    bg_color="#fee2e2",
                    icon_text="!",
                )
            ]

        metrics = state.result.metrics_for_mode(active_mode)
        if not metrics:
            return [
                self._message_card(
                    "Метрики для текущего режима отсутствуют",
                    "Плагин не вернул количественных показателей для выбранного режима анализа.",
                )
            ]

        cards: list[QtWidgets.QWidget] = []
        for metric in metrics:
            card = self._card(border_color="#f59e0b" if metric.is_abnormal else "#d6dee7")
            layout = QtWidgets.QHBoxLayout(card)
            layout.setContentsMargins(16, 16, 16, 16)
            layout.setSpacing(14)

            text_column = QtWidgets.QVBoxLayout()
            text_column.setSpacing(4)
            name = QtWidgets.QLabel(metric.name)
            name.setStyleSheet("font-weight: 600;")
            name.setWordWrap(True)
            reference = QtWidgets.QLabel(
                f"Ориентир: {metric.reference_text}" if metric.reference_text else "Ориентир не указан"
            )
            reference.setStyleSheet("color: #64748b;")
            comment = QtWidgets.QLabel(metric.comment or "Комментарий отсутствует.")
            comment.setStyleSheet("color: #475569;")
            comment.setWordWrap(True)
            text_column.addWidget(name)
            text_column.addWidget(reference)
            text_column.addWidget(comment)

            value_label = QtWidgets.QLabel(metric.display_value)
            value_label.setStyleSheet("font-size: 15pt; font-weight: 600;")
            value_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            value_label.setMinimumWidth(140)

            layout.addLayout(text_column, 1)
            layout.addWidget(value_label)
            cards.append(card)
        return cards

    def _build_explanation(self, state: AppState) -> list[QtWidgets.QWidget]:
        if not state.result:
            return [
                self._message_card(
                    "Пояснения будут показаны после анализа",
                    "В обучающем режиме здесь будет пошаговая интерпретация расчета и визуальных признаков.",
                )
            ]

        active_mode = state.active_mode
        if active_mode is None:
            return [
                self._message_card(
                    "Режим анализа не выбран",
                    "Выберите корректный режим анализа, чтобы показать пояснения.",
                    bg_color="#fee2e2",
                    icon_text="!",
                )
            ]

        steps = state.result.explanation_steps_for_mode(active_mode)
        if not steps and active_mode == AnalysisMode.CLINICAL and state.result.explanation_steps:
            return [
                self._message_card(
                    "Подробные пояснения скрыты",
                    "Для клинического режима оставлена компактная выдача. Переключитесь в обучающий режим, чтобы увидеть шаги интерпретации.",
                    bg_color="#dbeafe",
                    icon_text="S",
                )
            ]
        if not steps:
            return [
                self._message_card(
                    "Пояснения для текущего режима отсутствуют",
                    "Плагин не вернул шаги объяснения для выбранного режима.",
                )
            ]

        cards: list[QtWidgets.QWidget] = []
        for index, step in enumerate(steps, start=1):
            card = self._card()
            layout = QtWidgets.QHBoxLayout(card)
            layout.setContentsMargins(14, 14, 14, 14)
            layout.setSpacing(12)

            badge = QtWidgets.QLabel(str(index))
            badge.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(34, 34)
            badge.setStyleSheet("background: #dbeafe; color: #1e3a8a; border-radius: 17px; font-weight: 700;")

            content = QtWidgets.QVBoxLayout()
            content.setSpacing(4)
            title = QtWidgets.QLabel(step.title)
            title.setStyleSheet("font-weight: 600;")
            title.setWordWrap(True)
            description = QtWidgets.QLabel(step.description)
            description.setWordWrap(True)
            content.addWidget(title)
            content.addWidget(description)

            layout.addWidget(badge, 0, QtCore.Qt.AlignmentFlag.AlignTop)
            layout.addLayout(content, 1)
            cards.append(card)
        return cards

    def _build_notices(self, state: AppState) -> list[QtWidgets.QWidget]:
        if not state.result:
            return [
                self._message_card(
                    "Замечаний пока нет",
                    "После анализа здесь появятся предупреждения и диагностические оговорки.",
                    bg_color="#dcfce7",
                    icon_text="✓",
                )
            ]

        active_mode = state.active_mode
        if active_mode is None:
            return [
                self._message_card(
                    "Режим анализа не выбран",
                    "Выберите корректный режим анализа, чтобы показать замечания.",
                    bg_color="#fee2e2",
                    icon_text="!",
                )
            ]

        notices = state.result.notices_for_mode(active_mode)
        if not notices:
            return [
                self._message_card(
                    "Замечаний нет",
                    "Плагин не вернул предупреждений или дополнительных замечаний для текущего режима.",
                    bg_color="#dcfce7",
                    icon_text="✓",
                )
            ]

        cards: list[QtWidgets.QWidget] = []
        for notice in notices:
            card = self._card(
                bg_color=self._notice_bgcolor(notice.severity),
                border_color=self._notice_border_color(notice.severity),
            )
            layout = QtWidgets.QHBoxLayout(card)
            layout.setContentsMargins(16, 16, 16, 16)
            layout.setSpacing(12)

            icon = QtWidgets.QLabel(self._notice_icon(notice.severity))
            icon.setStyleSheet(f"font-weight: 700; color: {self._notice_icon_color(notice.severity)};")
            icon.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
            icon.setFixedWidth(20)
            message = QtWidgets.QLabel(notice.message)
            message.setWordWrap(True)
            layout.addWidget(icon)
            layout.addWidget(message, 1)
            cards.append(card)
        return cards

    def _card(self, *, bg_color: str = "#ffffff", border_color: str = "#d6dee7") -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("ResultCard")
        card.setStyleSheet(
            f"QFrame#ResultCard {{ background: {bg_color}; border: 1px solid {border_color}; border-radius: 16px; }}"
        )
        return card

    def _classification_color(self, classification: object | None) -> str:
        if classification is None:
            return "#b45309"
        if getattr(classification, "is_positive", None) is True:
            return "#dc2626"
        if getattr(classification, "is_positive", None) is False:
            return "#16a34a"
        return "#b45309"

    def _notice_bgcolor(self, severity: NoticeSeverity) -> str:
        return {
            NoticeSeverity.INFO: "#dbeafe",
            NoticeSeverity.WARNING: "#fef3c7",
            NoticeSeverity.ERROR: "#fee2e2",
        }[severity]

    def _notice_border_color(self, severity: NoticeSeverity) -> str:
        return {
            NoticeSeverity.INFO: "#bfdbfe",
            NoticeSeverity.WARNING: "#fde68a",
            NoticeSeverity.ERROR: "#fecaca",
        }[severity]

    def _notice_icon(self, severity: NoticeSeverity) -> str:
        return {
            NoticeSeverity.INFO: "i",
            NoticeSeverity.WARNING: "!",
            NoticeSeverity.ERROR: "×",
        }[severity]

    def _notice_icon_color(self, severity: NoticeSeverity) -> str:
        return {
            NoticeSeverity.INFO: "#1d4ed8",
            NoticeSeverity.WARNING: "#b45309",
            NoticeSeverity.ERROR: "#b91c1c",
        }[severity]

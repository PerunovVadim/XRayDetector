"""Хранилище задач анализа в памяти для асинхронного выполнения REST-запросов"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from uuid import uuid4

from lmmed.api import AnalysisTaskSnapshot, AnalysisTaskState
from lmmed.core.models import AnalysisMode, AnalysisResult
from lmmed.core.services import AnalyzeCore, load_medical_image_from_bytes


@dataclass(slots=True)
class _StoredAnalysisTask:
    task_id: str
    plugin_id: str
    mode: AnalysisMode
    file_name: str
    payload: bytes
    status: AnalysisTaskState = AnalysisTaskState.PENDING
    error: str | None = None
    result: AnalysisResult | None = None

    def to_snapshot(self) -> AnalysisTaskSnapshot:
        return AnalysisTaskSnapshot(
            task_id=self.task_id,
            plugin_id=self.plugin_id,
            mode=self.mode,
            status=self.status,
            error=self.error,
            result_available=self.result is not None,
        )


class AnalysisTaskStore:
    def __init__(self, analysis_core: AnalyzeCore, *, max_workers: int = 1) -> None:
        self._analysis_core = analysis_core
        self._lock = Lock()
        self._tasks: dict[str, _StoredAnalysisTask] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="lmmed-analysis")

    def create_task(
        self,
        *,
        payload: bytes,
        file_name: str,
        plugin_id: str,
        mode: AnalysisMode | str,
    ) -> AnalysisTaskSnapshot:
        normalized_mode = AnalysisMode.from_value(mode)
        if normalized_mode is None:
            raise ValueError(f"Неподдерживаемый режим анализа: {mode!r}")

        task = _StoredAnalysisTask(
            task_id=uuid4().hex,
            plugin_id=plugin_id,
            mode=normalized_mode,
            file_name=file_name,
            payload=payload,
        )
        with self._lock:
            self._tasks[task.task_id] = task

        self._executor.submit(self._run_task, task.task_id)
        return task.to_snapshot()

    def get_task_snapshot(self, task_id: str) -> AnalysisTaskSnapshot:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            return task.to_snapshot()

    def get_task_result(self, task_id: str) -> AnalysisResult:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            if task.status is AnalysisTaskState.FAILED:
                raise RuntimeError(task.error or "Задача анализа завершилась с ошибкой.")
            if task.status is not AnalysisTaskState.COMPLETED or task.result is None:
                raise LookupError(task_id)
            return task.result

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)

    def _run_task(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task.status = AnalysisTaskState.RUNNING
            plugin_id = task.plugin_id
            mode = task.mode
            file_name = task.file_name
            payload = task.payload

        try:
            image = load_medical_image_from_bytes(payload, file_name=file_name)
            result = self._analysis_core.analyze_image(image=image, plugin_id=plugin_id, mode=mode)
        except Exception as exc:
            with self._lock:
                task = self._tasks.get(task_id)
                if task is None:
                    return
                task.status = AnalysisTaskState.FAILED
                task.error = str(exc).strip() or exc.__class__.__name__
                task.payload = b""
            return

        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task.result = result
            task.status = AnalysisTaskState.COMPLETED
            task.error = None
            task.payload = b""

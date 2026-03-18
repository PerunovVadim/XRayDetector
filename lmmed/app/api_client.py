"""HTTP-клиент, через который настольный интерфейс работает с сервером анализа"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from urllib import error, parse, request

from lmmed.api import (
    AnalysisTaskSnapshot,
    AnalysisTaskState,
    deserialize_analysis_result,
    deserialize_analysis_task_snapshot,
    deserialize_plugin_descriptor,
)
from lmmed.core.models import AnalysisMode, AnalysisResult
from lmmed.core.registry import PluginDescriptor


DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
DEFAULT_REQUEST_TIMEOUT = 15.0
DEFAULT_ANALYSIS_TIMEOUT = 300.0


class ApiClientError(RuntimeError):
    """Выбрасывается, когда настольный клиент не может выполнить API-запрос"""


class AnalysisApiClient:
    def __init__(
        self,
        *,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        analysis_timeout: float = DEFAULT_ANALYSIS_TIMEOUT,
    ) -> None:
        self.base_url = DEFAULT_SERVER_URL
        self.request_timeout = request_timeout
        self.analysis_timeout = analysis_timeout

    def get_available_plugins(self) -> list[PluginDescriptor]:
        payload = self._request_json("GET", "/plugins")
        if not isinstance(payload, list):
            raise ApiClientError("От сервера анализа получены некорректные данные о плагинах")
        return [
            deserialize_plugin_descriptor(item)
            for item in payload
            if isinstance(item, dict)
        ]

    def reload_plugins(self) -> list[PluginDescriptor]:
        payload = self._request_json("POST", "/reload-plugins")
        if not isinstance(payload, list):
            raise ApiClientError("От сервера анализа получены некорректные данные после перезагрузки плагинов")
        return [
            deserialize_plugin_descriptor(item)
            for item in payload
            if isinstance(item, dict)
        ]

    def analyze_image(
        self,
        *,
        file_name: str,
        file_bytes: bytes,
        plugin_id: str,
        mode: AnalysisMode | str,
    ) -> AnalysisResult:
        normalized_mode = AnalysisMode.from_value(mode)
        if normalized_mode is None:
            raise ApiClientError(f"Неподдерживаемый режим анализа: {mode!r}")
        if not file_bytes:
            raise ApiClientError("Пустое содержимое изображения")

        query = parse.urlencode(
            {
                "plugin_id": plugin_id,
                "mode": normalized_mode.value,
                "file_name": _safe_upload_name(file_name),
            }
        )
        payload = self._request_json(
            "POST",
            f"/analyze?{query}",
            data=file_bytes,
            headers={"Content-Type": "application/octet-stream"},
            timeout=self.analysis_timeout,
        )
        if not isinstance(payload, dict):
            raise ApiClientError("От сервера анализа получены некорректные данные анализа")
        return deserialize_analysis_result(payload)

    def create_analysis_task(
        self,
        *,
        file_name: str,
        file_bytes: bytes,
        plugin_id: str,
        mode: AnalysisMode | str,
    ) -> AnalysisTaskSnapshot:
        normalized_mode = AnalysisMode.from_value(mode)
        if normalized_mode is None:
            raise ApiClientError(f"Неподдерживаемый режим анализа: {mode!r}")
        if not file_bytes:
            raise ApiClientError("Пустое содержимое изображения")

        query = parse.urlencode(
            {
                "plugin_id": plugin_id,
                "mode": normalized_mode.value,
                "file_name": _safe_upload_name(file_name),
            }
        )
        payload = self._request_json(
            "POST",
            f"/analysis-tasks?{query}",
            data=file_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        if not isinstance(payload, dict):
            raise ApiClientError("От сервера анализа получены некорректные данные задачи анализа")
        return deserialize_analysis_task_snapshot(payload)

    def get_analysis_task(self, task_id: str) -> AnalysisTaskSnapshot:
        payload = self._request_json("GET", f"/analysis-tasks/{parse.quote(task_id, safe='')}")
        if not isinstance(payload, dict):
            raise ApiClientError("От сервера анализа получены некорректные данные о статусе задачи анализа")
        return deserialize_analysis_task_snapshot(payload)

    def get_analysis_task_result(self, task_id: str) -> AnalysisResult:
        payload = self._request_json(
            "GET",
            f"/analysis-tasks/{parse.quote(task_id, safe='')}/result",
            timeout=self.analysis_timeout,
        )
        if not isinstance(payload, dict):
            raise ApiClientError("От сервера анализа получены некорректные данные результата задачи анализа")
        return deserialize_analysis_result(payload)

    def wait_for_analysis_task(
        self,
        task_id: str,
        *,
        poll_interval: float = 1.0,
        timeout: float | None = None,
    ) -> AnalysisResult:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            task = self.get_analysis_task(task_id)
            if task.status is AnalysisTaskState.COMPLETED:
                return self.get_analysis_task_result(task_id)
            if task.status is AnalysisTaskState.FAILED:
                raise ApiClientError(task.error or "Задача анализа завершилась с ошибкой")
            if deadline is not None and time.monotonic() >= deadline:
                raise ApiClientError(_format_timeout_error(self.base_url, timeout or self.analysis_timeout))
            time.sleep(max(0.1, poll_interval))

    def health(self) -> dict[str, object]:
        payload = self._request_json("GET", "/health")
        if not isinstance(payload, dict):
            raise ApiClientError("От сервера анализа получены некорректные данные проверки состояния")
        return payload

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> object:
        request_headers = {"Accept": "application/json"}
        if headers:
            request_headers.update(headers)

        http_request = request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=request_headers,
            method=method,
        )
        effective_timeout = self.request_timeout if timeout is None else timeout
        try:
            with request.urlopen(http_request, timeout=effective_timeout) as response:
                payload = response.read().decode("utf-8")
        except error.HTTPError as exc:
            raise ApiClientError(_format_http_error(exc)) from exc
        except socket.timeout as exc:
            raise ApiClientError(_format_timeout_error(self.base_url, effective_timeout)) from exc
        except error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError):
                raise ApiClientError(_format_timeout_error(self.base_url, effective_timeout)) from exc
            raise ApiClientError(
                f"Не удалось подключиться к серверу анализа по адресу {self.base_url}: {reason}"
            ) from exc

        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ApiClientError("Сервер анализа вернул некорректный JSON") from exc


def _safe_upload_name(file_name: str) -> str:
    candidate = Path(file_name or "upload").name or "upload"
    suffix = Path(candidate).suffix.lower()
    if suffix:
        return f"upload{suffix}"
    return "upload"


def _format_http_error(exc: error.HTTPError) -> str:
    response_body = ""
    try:
        response_body = exc.read().decode("utf-8")
    except Exception:
        response_body = ""

    if response_body:
        try:
            payload = json.loads(response_body)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            detail = payload.get("detail")
            if isinstance(detail, str) and detail:
                return detail

    return f"Сервер анализа вернул HTTP {exc.code}."


def _format_timeout_error(base_url: str, timeout_seconds: float) -> str:
    rounded_timeout = int(round(timeout_seconds))
    return (
        f"Сервер анализа по адресу {base_url} не ответил за {rounded_timeout} с. "
        "Возможно, анализ всё ещё выполняется на сервере"
    )

"""Приложение FastAPI, которое публикует ядро анализа по REST"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Request

from lmmed.api import (
    serialize_analysis_result,
    serialize_analysis_task_snapshot,
    serialize_plugin_descriptor,
)
from lmmed.core.services import AnalyzeCore, load_medical_image_from_bytes
from lmmed.server.task_store import AnalysisTaskStore


def create_app() -> FastAPI:
    app = FastAPI(
        title="Сервер анализа LMMed",
        version="0.1.0",
        description="REST API для обнаружения плагинов и анализа изображений.",
    )
    app.state.analysis_core = AnalyzeCore()
    app.state.analysis_tasks = AnalysisTaskStore(app.state.analysis_core)

    @app.on_event("shutdown")
    def shutdown_analysis_tasks() -> None:
        task_store: AnalysisTaskStore = app.state.analysis_tasks
        task_store.shutdown()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/plugins")
    def get_plugins() -> list[dict[str, object]]:
        core: AnalyzeCore = app.state.analysis_core
        return [
            serialize_plugin_descriptor(plugin)
            for plugin in core.get_available_plugins()
        ]

    @app.post("/reload-plugins")
    def reload_plugins() -> list[dict[str, object]]:
        core: AnalyzeCore = app.state.analysis_core
        core.reload_plugins()
        return [
            serialize_plugin_descriptor(plugin)
            for plugin in core.get_available_plugins()
        ]

    @app.post("/analysis-tasks")
    async def create_analysis_task(
        request: Request,
        plugin_id: str = Query(..., min_length=1),
        mode: str = Query(..., min_length=1),
        file_name: str = Query("upload"),
    ) -> dict[str, object]:
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="Пустое содержимое изображения.")

        task_store: AnalysisTaskStore = app.state.analysis_tasks
        try:
            task = task_store.create_task(
                payload=payload,
                file_name=file_name,
                plugin_id=plugin_id,
                mode=mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return serialize_analysis_task_snapshot(task)

    @app.get("/analysis-tasks/{task_id}")
    def get_analysis_task(task_id: str) -> dict[str, object]:
        task_store: AnalysisTaskStore = app.state.analysis_tasks
        try:
            task = task_store.get_task_snapshot(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Задача анализа не найдена: {task_id}") from exc
        return serialize_analysis_task_snapshot(task)

    @app.get("/analysis-tasks/{task_id}/result")
    def get_analysis_task_result(task_id: str) -> dict[str, object]:
        task_store: AnalysisTaskStore = app.state.analysis_tasks
        try:
            result = task_store.get_task_result(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Задача анализа не найдена: {task_id}") from exc
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=f"Задача анализа ещё не завершена: {task_id}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return serialize_analysis_result(result)

    @app.post("/analyze")
    async def analyze(
        request: Request,
        plugin_id: str = Query(..., min_length=1),
        mode: str = Query(..., min_length=1),
        file_name: str = Query("upload"),
    ) -> dict[str, object]:
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="Пустое содержимое изображения.")

        try:
            image = load_medical_image_from_bytes(payload, file_name=file_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Не удалось разобрать изображение: {exc}") from exc

        core: AnalyzeCore = app.state.analysis_core
        try:
            result = core.analyze_image(image=image, plugin_id=plugin_id, mode=mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return serialize_analysis_result(result)

    return app


app = create_app()

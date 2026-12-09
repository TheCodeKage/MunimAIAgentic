"""FastAPI application factory wrapping the munim_agent library."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from munim_agent import AgentResponse, MunimService, STTError, TranscriptionResult
from munim_api.config import ApiConfig
from munim_api.schemas import (
    AudioProcessResponse,
    HealthResponse,
    ResumeRequest,
    TextProcessRequest,
)


def _read_audio_upload(file: UploadFile, max_bytes: int) -> tuple[bytes, str]:
    data = file.file.read(max_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(data) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded audio exceeds maximum allowed size of {max_mb} MB.",
        )
    return data, file.filename or "audio.ogg"


def _get_service(request: Request) -> MunimService:
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        raise HTTPException(status_code=503, detail="MunimService is not initialized.")
    return svc


def create_app(
    service: MunimService | None = None,
    max_audio_mb: int | None = None,
    api_config: ApiConfig | None = None,
) -> FastAPI:
    """Build a FastAPI application backed by MunimService."""
    resolved_api_config = api_config or ApiConfig.from_env()
    resolved_max_mb = max_audio_mb if max_audio_mb is not None else resolved_api_config.max_audio_mb
    max_audio_bytes = max(1, resolved_max_mb) * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_service = service is None
        active_service = service or MunimService.from_env()
        app.state.service = active_service
        active_service.warmup()
        try:
            yield
        finally:
            if owns_service:
                active_service.close()

    app = FastAPI(
        title="MunimAgentic API",
        version="0.1.0",
        description="FastAPI wrapper for MunimAgentic (Whisper STT + LangChain Ledger Agent).",
        lifespan=lifespan,
    )
    if resolved_api_config.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_api_config.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    if service is not None:
        app.state.service = service

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        svc = _get_service(request)
        return HealthResponse(
            status="ok",
            llm_provider=svc.config.provider,
            model_name=svc.config.model_name,
            ledger_provider=svc.config.ledger_provider,
            stt_model_size=svc.stt_config.model_size,
            stt_loaded=svc.transcriber.is_loaded,
        )

    @app.post("/v1/text/process", response_model=AgentResponse)
    def process_text(request: Request, body: TextProcessRequest) -> AgentResponse:
        svc = _get_service(request)
        return svc.process_text(
            text=body.text,
            confidence=body.confidence,
            thread_id=body.thread_id,
            low_confidence_words=body.low_confidence_words or None,
        )

    @app.post("/v1/threads/{thread_id}/resume", response_model=AgentResponse)
    def resume_thread(request: Request, thread_id: str, body: ResumeRequest) -> AgentResponse:
        svc = _get_service(request)
        return svc.resume(thread_id=thread_id, selection=body.selection)

    @app.post("/v1/audio/transcribe", response_model=TranscriptionResult)
    def transcribe_audio(
        request: Request,
        file: UploadFile = File(...),
        lang: str | None = Form(None),
    ) -> TranscriptionResult:
        svc = _get_service(request)
        effective_lang = lang if (lang is not None and lang.strip()) else svc.stt_config.default_lang
        data, filename = _read_audio_upload(file, max_bytes=max_audio_bytes)
        try:
            return svc.transcribe_bytes(data=data, filename=filename, lang=effective_lang)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except STTError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/audio/process", response_model=AudioProcessResponse)
    def process_audio(
        request: Request,
        file: UploadFile = File(...),
        lang: str | None = Form(None),
        thread_id: str | None = Form(None),
    ) -> AudioProcessResponse:
        svc = _get_service(request)
        effective_lang = lang if (lang is not None and lang.strip()) else svc.stt_config.default_lang
        data, filename = _read_audio_upload(file, max_bytes=max_audio_bytes)
        try:
            transcription, result = svc.process_audio_bytes(
                data=data,
                filename=filename,
                lang=effective_lang,
                thread_id=thread_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except STTError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return AudioProcessResponse(transcription=transcription, result=result)

    return app

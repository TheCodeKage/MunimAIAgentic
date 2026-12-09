"""Request and response schemas for the Munim FastAPI wrapper."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from munim_agent.schemas import AgentResponse
from munim_agent.stt import TranscriptionResult


class TextProcessRequest(BaseModel):
    """Payload for processing a text ledger command."""

    text: str = Field(..., min_length=1, description="Natural language ledger command or query.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="ASR/NLU confidence score [0.0, 1.0].")
    thread_id: str | None = Field(default=None, description="Optional conversation thread ID.")
    low_confidence_words: list[tuple[str, float]] = Field(
        default_factory=list,
        description="Optional list of (word, probability) pairs flagged as shaky.",
    )


class ResumeRequest(BaseModel):
    """Payload for resuming an interrupted confirmation thread."""

    selection: str | dict[str, Any] = Field(..., description="Selected option or structured confirmation decision.")


class AudioProcessResponse(BaseModel):
    """Combined STT transcription and deterministic ledger agent output."""

    transcription: TranscriptionResult
    result: AgentResponse


class HealthResponse(BaseModel):
    """Health check response describing active LLM, provider, and STT status."""

    status: Literal["ok"] = "ok"
    llm_provider: str
    model_name: str
    ledger_provider: str
    stt_model_size: str
    stt_loaded: bool

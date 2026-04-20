from typing import Literal

from pydantic import BaseModel

from extraction_pipeline.extraction.schemas import ExtractionEvidence


class PastAttempt(BaseModel):
    approximate_date: str | None = None
    days_ago: int | None = None
    method: str | None = None
    lethality: Literal["low", "moderate", "high"] | None = None
    required_medical_care: bool | None = None
    evidence: list[ExtractionEvidence] = []


class SelfHarmHistoryOutput(BaseModel):
    any_lifetime_attempts: bool | None = None
    attempts: list[PastAttempt] = []
    denied_explicitly: bool = False

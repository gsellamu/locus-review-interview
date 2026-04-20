from typing import Literal

from pydantic import BaseModel

from extraction_pipeline.extraction.schemas import ExtractionEvidence


class HomicidalIdeation(BaseModel):
    present: bool
    target: str | None = None
    intent: bool | None = None
    plan: str | None = None
    means_available: bool | None = None
    timeframe: Literal["current", "recent", "past"] | None = None
    evidence: list[ExtractionEvidence] = []


class HomicidalityOutput(BaseModel):
    ideation: HomicidalIdeation | None = None
    denied_explicitly: bool = False

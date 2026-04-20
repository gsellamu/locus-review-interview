from typing import Literal

from pydantic import BaseModel

from extraction_pipeline.extraction.schemas import ExtractionEvidence


class SuicidalIdeation(BaseModel):
    present: bool
    frequency: Literal["none", "occasional", "frequent", "constant"] | None = None
    intent: bool | None = None
    plan: str | None = None
    means_available: bool | None = None  # ternary: True/False/None for unknown
    timeframe: Literal["current", "recent", "past"] | None = None
    evidence: list[ExtractionEvidence] = []


class SuicidalityOutput(BaseModel):
    ideation: SuicidalIdeation | None = None  # None iff explicitly denied
    denied_explicitly: bool = False

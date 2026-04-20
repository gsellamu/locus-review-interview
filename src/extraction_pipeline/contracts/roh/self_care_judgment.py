from typing import Literal

from pydantic import BaseModel

from extraction_pipeline.extraction.schemas import ExtractionEvidence


class SelfCareJudgmentOutput(BaseModel):
    can_meet_basic_needs: bool | None = None
    insight: Literal["intact", "limited", "absent"] | None = None
    judgment: Literal["intact", "limited", "severely_impaired"] | None = None
    impulse_control: Literal["intact", "limited", "severely_impaired"] | None = None
    evidence: list[ExtractionEvidence] = []

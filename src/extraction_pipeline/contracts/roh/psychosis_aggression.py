from typing import Literal

from pydantic import BaseModel

from extraction_pipeline.extraction.schemas import ExtractionEvidence


class CommandHallucinations(BaseModel):
    present: bool
    directs_harm_to_self: bool | None = None
    directs_harm_to_others: bool | None = None
    patient_can_resist: bool | None = None
    evidence: list[ExtractionEvidence] = []


class AggressionHistory(BaseModel):
    recent_incidents: bool | None = None
    severity: Literal["verbal", "physical_no_injury", "physical_injury"] | None = None
    timeframe: Literal["current_episode", "past_year", "remote"] | None = None
    evidence: list[ExtractionEvidence] = []


class PsychosisAggressionOutput(BaseModel):
    command_hallucinations: CommandHallucinations | None = None
    aggression: AggressionHistory | None = None

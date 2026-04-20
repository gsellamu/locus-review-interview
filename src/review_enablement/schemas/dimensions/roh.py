from pydantic import computed_field

from extraction_pipeline.contracts.roh.homicidality import HomicidalityOutput as Homicidality
from extraction_pipeline.contracts.roh.psychosis_aggression import (
    PsychosisAggressionOutput as PsychosisAggression,
)
from extraction_pipeline.contracts.roh.self_care_judgment import (
    SelfCareJudgmentOutput as SelfCareJudgment,
)
from extraction_pipeline.contracts.roh.self_harm_history import (
    PastAttempt,
)
from extraction_pipeline.contracts.roh.self_harm_history import (
    SelfHarmHistoryOutput as SelfHarmHistory,
)
from extraction_pipeline.contracts.roh.suicidality import SuicidalityOutput as Suicidality
from review_enablement.schemas.review_data import BaseReviewData

__all__ = [
    "Suicidality",
    "Homicidality",
    "SelfHarmHistory",
    "PsychosisAggression",
    "SelfCareJudgment",
    "LocusROHReviewData",
]


class LocusROHReviewData(BaseReviewData):
    """Risk of Harm dimension data — 1:1 to the 5 ROH extraction modules."""

    suicidality: Suicidality | None = None
    homicidality: Homicidality | None = None
    self_harm_history: SelfHarmHistory | None = None
    psychosis_aggression: PsychosisAggression | None = None
    self_care_judgment: SelfCareJudgment | None = None

    @computed_field
    @property
    def most_recent_attempt(self) -> PastAttempt | None:
        """Most recent attempt by days_ago ascending (None pushed to end). Read-only view."""
        if self.self_harm_history is None or not self.self_harm_history.attempts:
            return None
        return min(
            self.self_harm_history.attempts,
            key=lambda a: (a.days_ago is None, a.days_ago or 0),
        )

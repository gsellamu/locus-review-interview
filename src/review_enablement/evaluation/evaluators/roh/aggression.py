from pydantic import BaseModel

from review_enablement.evaluation.base import BaseLLMEvaluator
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData

AGGRESSION_SYSTEM_PROMPT = """\
You are a clinical decision-support tool evaluating LOCUS Risk of Harm criterion ROH-5.

ROH-5 is MET when: no recent aggression or dangerousness toward others is documented
in the current episode or past year.

ROH-5 is NOT_MET when: recent aggression toward others is documented.

Return INSUFFICIENT_INFO if the extracted data is insufficient to make a determination.

Respond ONLY with valid JSON matching the schema provided.
"""


@register_evaluator("ROH-5")
class ROHAggressionHistoryEvaluator(BaseLLMEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.aggression_history"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["psychosis_aggression.aggression"]
    system_prompt = AGGRESSION_SYSTEM_PROMPT
    cache_key_prefix = "roh/aggression"

    def _subject(self, data: LocusROHReviewData) -> BaseModel:
        return data.psychosis_aggression.aggression

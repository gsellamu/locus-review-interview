from pydantic import BaseModel

from review_enablement.evaluation.base import BaseLLMEvaluator
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData

COMMAND_HALLUCINATIONS_SYSTEM_PROMPT = """\
You are a clinical decision-support tool evaluating LOCUS Risk of Harm criterion ROH-4.

ROH-4 is MET when: no command hallucinations directing harm to self or others are present,
or if present the patient demonstrates the ability to resist them.

ROH-4 is NOT_MET when: command hallucinations directing harm are present and the patient
cannot resist acting on them.

Return INSUFFICIENT_INFO if the extracted data is insufficient to make a determination.

Respond ONLY with valid JSON matching the schema provided.
"""


@register_evaluator("ROH-4")
class ROHCommandHallucinationsEvaluator(BaseLLMEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.command_hallucinations"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["psychosis_aggression.command_hallucinations"]
    system_prompt = COMMAND_HALLUCINATIONS_SYSTEM_PROMPT
    cache_key_prefix = "roh/command_hallucinations"

    def _subject(self, data: LocusROHReviewData) -> BaseModel:
        return data.psychosis_aggression.command_hallucinations

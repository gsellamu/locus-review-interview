from review_enablement.evaluation.base import BaseLLMEvaluator
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import Homicidality, LocusROHReviewData

HOMICIDAL_IDEATION_SYSTEM_PROMPT = """\
You are a clinical decision-support tool evaluating LOCUS Risk of Harm criterion ROH-2.

ROH-2 is MET when: current homicidal ideation is absent, or if present is passive
without identified target, plan, or intent to act.

ROH-2 is NOT_MET when: homicidal ideation is present with identified target, plan, or intent.

Return INSUFFICIENT_INFO if the extracted data is insufficient to make a determination.

Respond ONLY with valid JSON matching the schema provided.
"""


@register_evaluator("ROH-2")
class ROHHomicidalIdeationEvaluator(BaseLLMEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.homicidal_ideation"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["homicidality"]
    system_prompt = HOMICIDAL_IDEATION_SYSTEM_PROMPT
    cache_key_prefix = "roh/homicidal_ideation"

    def _subject(self, data: LocusROHReviewData) -> Homicidality:
        return data.homicidality

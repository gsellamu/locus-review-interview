from pydantic import BaseModel


class ExtractionEvidence(BaseModel):
    evidence_text: str
    source: str  # "clinical_note"
    char_start: int | None = None
    char_end: int | None = None


class QuestionDefinition(BaseModel):
    question_id: str
    question: str
    required: bool = True


class QuestionExtractionResult(BaseModel):
    question_id: str
    answer: str | None
    evidence: list[ExtractionEvidence] = []
    error: str | None = None


class ModuleExtractionResult(BaseModel):
    module_id: str
    question_results: list[QuestionExtractionResult]
    output: BaseModel | None = None
    errors: list[str] = []
    processing_time_seconds: float | None = None

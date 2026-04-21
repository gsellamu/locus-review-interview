from pydantic import BaseModel


class ExtractionEvidence(BaseModel):
    evidence_text: str
    source: str  # "clinical_note"
    char_start: int | None = None
    char_end: int | None = None


class QuestionDefinition(BaseModel):
    question_id: str
    question: str


class ModuleExtractionResult(BaseModel):
    module_id: str
    output: BaseModel | None = None
    errors: list[str] = []
    processing_time_seconds: float | None = None

from typing import Literal

from pydantic import BaseModel


class FieldSource(BaseModel):
    source_type: Literal["extracted", "missing"]
    source_id: str | None = None


class BaseReviewData(BaseModel):
    dimension: str
    review_context: str
    case_id: str
    patient_age: int | None = None
    field_sources: dict[str, FieldSource] = {}

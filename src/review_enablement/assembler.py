from extraction_pipeline.extraction.base import EmptyOutput
from extraction_pipeline.extraction.registry import get_module
from review_enablement.models import RunStatus
from review_enablement.schemas.dimensions.roh import LocusROHReviewData
from review_enablement.schemas.review_data import BaseReviewData, FieldSource

_ROH_FIELD_MAP: dict[str, str] = {
    "suicidality": "suicidality",
    "homicidality": "homicidality",
    "self_harm_history": "self_harm_history",
    "psychosis_aggression": "psychosis_aggression",
    "self_care_judgment": "self_care_judgment",
}


def _assemble_locus_roh(case: object, extraction_run: object) -> LocusROHReviewData:
    data = LocusROHReviewData(
        dimension="ROH",
        review_context=case.review_context,
        case_id=case.case_id,
        patient_age=case.patient_age,
    )
    for row in extraction_run.module_results.all():
        module_cls = get_module(row.module_id)
        schema = module_cls.output_schema
        if row.status != RunStatus.COMPLETED or schema is EmptyOutput or not row.extracted_fields:
            continue
        field_name = _ROH_FIELD_MAP[row.module_id]
        # ValidationError propagates — loud boundary, no silent degrade.
        setattr(data, field_name, schema.model_validate(row.extracted_fields))
        data.field_sources[field_name] = FieldSource(
            source_type="extracted", source_id=row.module_id
        )
    for module_id, field_name in _ROH_FIELD_MAP.items():
        if field_name not in data.field_sources:
            data.field_sources[field_name] = FieldSource(source_type="missing", source_id=module_id)
    return data


class ReviewDataAssembler:
    _BUILDERS = {
        ("ROH", "INITIAL"): _assemble_locus_roh,
        ("ROH", "CONCURRENT"): _assemble_locus_roh,
    }

    def assemble(self, case: object, extraction_run: object) -> BaseReviewData:
        key = ("ROH", case.review_context)
        try:
            builder = self._BUILDERS[key]
        except KeyError as err:
            raise ValueError(f"No builder registered for {key}") from err
        return builder(case, extraction_run)

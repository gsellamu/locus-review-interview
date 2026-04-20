from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from extraction_pipeline.extraction.registry import all_modules

if TYPE_CHECKING:
    from llm.client import LLMClient

logger = logging.getLogger(__name__)


class ExtractionPipelineRunner:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def run(self, document: object) -> object:
        from django.utils import timezone

        from review_enablement.models import ExtractionModuleResult, ExtractionRun, RunStatus

        extraction_run = ExtractionRun.objects.create(
            case=document.case,
            status=RunStatus.RUNNING,
            document_ids=[document.pk],
            started_at=timezone.now(),
        )

        modules = all_modules()
        for module_cls in modules:
            module = module_cls()
            logger.info("Running module %s", module.module_id)
            result = module.extract(document.text, self.llm)

            extracted_fields: dict = {}
            evidence: list = []
            status = RunStatus.COMPLETED

            if result.output is not None:
                extracted_fields = result.output.model_dump()
                for qr in result.question_results:
                    for ev in qr.evidence:
                        evidence.append(ev.model_dump())

            if result.errors:
                status = RunStatus.FAILED

            ExtractionModuleResult.objects.create(
                extraction_run=extraction_run,
                module_id=module.module_id,
                module_name=module.module_name,
                status=status,
                extracted_fields=extracted_fields,
                evidence=evidence,
                processing_time_seconds=result.processing_time_seconds,
                errors=result.errors,
            )

        failed_ids = list(
            extraction_run.module_results.filter(status=RunStatus.FAILED).values_list(
                "module_id", flat=True
            )
        )
        if failed_ids:
            extraction_run.status = RunStatus.FAILED
            extraction_run.error_message = f"Modules failed: {', '.join(failed_ids)}"
        else:
            extraction_run.status = RunStatus.COMPLETED
        extraction_run.completed_at = timezone.now()
        extraction_run.save(update_fields=["status", "completed_at", "error_message"])

        return extraction_run

import argparse
import os

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from cases.models import Case
from extraction_pipeline.extraction.runner import ExtractionPipelineRunner
from llm.client import LLMClient
from llm.providers import resolve_provider
from review_enablement.assembler import ReviewDataAssembler
from review_enablement.evaluation.evaluators import (
    roh as _roh_evaluators,  # noqa: F401 trigger registration
)
from review_enablement.evaluation.tree_evaluator import CriteriaTreeEvaluator
from review_enablement.guidelines.roh import ROH_TREE
from review_enablement.models import CriterionEvaluation, EvaluationRun, RunStatus
from review_enablement.scoring.roh import RiskOfHarmScorer


class Command(BaseCommand):
    help = "Run an end-to-end LOCUS review for a case."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("case_id", type=str)

    def handle(self, *args: object, **options: object) -> None:
        case_id = str(options["case_id"])

        try:
            case = Case.objects.get(case_id=case_id)
        except Case.DoesNotExist as err:
            raise CommandError(f"Case '{case_id}' not found. Run seed_case first.") from err

        document = case.documents.order_by("-uploaded_at").first()
        if document is None:
            raise CommandError(f"Case '{case_id}' has no documents.")

        llm_mode = os.environ.get("LLM_MODE", "cache")
        if llm_mode in ("live", "record"):
            try:
                spec = resolve_provider()
            except ValueError as exc:
                raise CommandError(str(exc)) from exc
            if not os.environ.get(spec.api_key_env):
                provider_name = os.environ.get("LLM_PROVIDER", "anthropic")
                raise CommandError(
                    f"{spec.api_key_env} is not set but LLM_MODE is "
                    f"'{llm_mode}' and LLM_PROVIDER is '{provider_name}'. "
                    f"Export {spec.api_key_env} or set LLM_MODE=cache."
                )

        llm = LLMClient()

        # Step 1 + 2: extraction
        self.stdout.write(f"Case: {case_id:<40} Context: {case.review_context}")
        runner = ExtractionPipelineRunner(llm)
        extraction_run = runner.run(document)

        total_time = sum(
            (r.processing_time_seconds or 0) for r in extraction_run.module_results.all()
        )
        module_count = extraction_run.module_results.count()
        self.stdout.write(
            f"Extraction run #{extraction_run.pk} "
            f"({extraction_run.status}, {module_count} modules, {total_time:.1f}s)"
        )
        for mr in extraction_run.module_results.order_by("module_id"):
            mark = "✔" if mr.status == RunStatus.COMPLETED else "✘"
            self.stdout.write(f"  {mark} {mr.module_id:<24} → {mr.module_name}")

        self.stdout.write("")

        # Step 3: assemble review data
        assembler = ReviewDataAssembler()
        review_data = assembler.assemble(case, extraction_run)
        all_extracted = all(
            fs.source_type == "extracted" for fs in review_data.field_sources.values()
        )
        sources_note = "all extracted" if all_extracted else "some missing"
        self.stdout.write(
            f"Review data: {type(review_data).__name__:<30} field_sources: {sources_note}"
        )
        self.stdout.write("")

        # Step 4: evaluate
        eval_run = EvaluationRun.objects.create(
            extraction_run=extraction_run,
            dimension="ROH",
            status=RunStatus.RUNNING,
            started_at=timezone.now(),
        )
        tree_result = CriteriaTreeEvaluator(llm).evaluate_tree(ROH_TREE, review_data)

        criterion_results: dict[str, str] = {}
        criterion_evaluations: list[CriterionEvaluation] = []
        for cr in tree_result.criterion_results:
            criterion_results[cr.code] = cr.result
            criterion_evaluations.append(
                CriterionEvaluation(
                    evaluation_run=eval_run,
                    criterion_code=cr.code,
                    criterion_text=cr.text,
                    result=cr.result,
                    evaluator_id=cr.evaluator_id,
                    reasoning=cr.reasoning,
                    evidence_references=cr.evidence_references,
                    confidence=cr.confidence,
                )
            )
        CriterionEvaluation.objects.bulk_create(criterion_evaluations)

        # Step 5: score
        scoring = RiskOfHarmScorer().score(criterion_results)

        eval_run.status = RunStatus.COMPLETED
        eval_run.tree_result = tree_result.result
        eval_run.dimension_score = scoring.score
        eval_run.completed_at = timezone.now()
        eval_run.save(update_fields=["status", "tree_result", "dimension_score", "completed_at"])

        # Step 6: print summary
        self.stdout.write(f"Evaluation run #{eval_run.pk} ({eval_run.status})")
        for cr in tree_result.criterion_results:
            reasoning_short = (cr.reasoning or "")[:80]
            self.stdout.write(f"  {cr.code:<6} {cr.result:<20} {reasoning_short}")

        not_met_count = sum(1 for r in criterion_results.values() if r == "NOT_MET")
        self.stdout.write(
            f"  Tree: {tree_result.result} (AND root — {not_met_count} children not met)"
        )
        if scoring.score is not None:
            self.stdout.write(
                self.style.SUCCESS(
                    f'  Risk of Harm score: {scoring.score}  (rule: "{scoring.rule}")'
                )
            )
        else:
            self.stdout.write(self.style.WARNING(f"  Risk of Harm score: None  ({scoring.reason})"))

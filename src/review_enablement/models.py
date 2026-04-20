from django.db import models


class RunStatus(models.TextChoices):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ExtractionRun(models.Model):
    case = models.ForeignKey("cases.Case", on_delete=models.CASCADE, related_name="extraction_runs")
    status = models.CharField(max_length=16, choices=RunStatus.choices, default=RunStatus.PENDING)
    document_ids = models.JSONField(default=list)
    started_at = models.DateTimeField(null=True)
    completed_at = models.DateTimeField(null=True)
    error_message = models.TextField(blank=True)

    def __str__(self) -> str:
        return f"ExtractionRun #{self.pk} [{self.status}]"


class ExtractionModuleResult(models.Model):
    extraction_run = models.ForeignKey(
        ExtractionRun, on_delete=models.CASCADE, related_name="module_results"
    )
    module_id = models.CharField(max_length=100)
    module_name = models.CharField(max_length=200)
    status = models.CharField(max_length=16, choices=RunStatus.choices)
    extracted_fields = models.JSONField(default=dict)
    evidence = models.JSONField(default=list)
    processing_time_seconds = models.FloatField(null=True)
    errors = models.JSONField(default=list)

    class Meta:
        unique_together = [("extraction_run", "module_id")]

    def __str__(self) -> str:
        return f"{self.module_id} [{self.status}]"


class EvaluationRun(models.Model):
    extraction_run = models.ForeignKey(
        ExtractionRun, on_delete=models.CASCADE, related_name="evaluation_runs"
    )
    dimension = models.CharField(max_length=32)
    status = models.CharField(max_length=16, choices=RunStatus.choices)
    tree_result = models.CharField(max_length=20, null=True)
    dimension_score = models.IntegerField(null=True)
    started_at = models.DateTimeField(null=True)
    completed_at = models.DateTimeField(null=True)

    def __str__(self) -> str:
        return f"EvaluationRun #{self.pk} [{self.dimension}]"


class CriterionEvaluation(models.Model):
    evaluation_run = models.ForeignKey(
        EvaluationRun, on_delete=models.CASCADE, related_name="criterion_evaluations"
    )
    criterion_code = models.CharField(max_length=50, db_index=True)
    criterion_text = models.TextField()
    result = models.CharField(max_length=20)
    evaluator_id = models.CharField(max_length=100, blank=True)
    reasoning = models.TextField(blank=True)
    evidence_references = models.JSONField(default=list)
    confidence = models.FloatField(null=True)

    def __str__(self) -> str:
        return f"{self.criterion_code}: {self.result}"

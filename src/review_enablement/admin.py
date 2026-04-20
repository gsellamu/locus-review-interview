from django.contrib import admin

from review_enablement.models import EvaluationRun, ExtractionRun


@admin.register(ExtractionRun)
class ExtractionRunAdmin(admin.ModelAdmin):
    list_display = ["pk", "case", "status", "started_at", "completed_at"]
    list_filter = ["status"]


@admin.register(EvaluationRun)
class EvaluationRunAdmin(admin.ModelAdmin):
    list_display = ["pk", "dimension", "status", "tree_result", "dimension_score"]
    list_filter = ["status", "dimension"]

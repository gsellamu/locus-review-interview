from django.contrib import admin

from cases.models import Case, ClinicalDocument


@admin.register(Case)
class CaseAdmin(admin.ModelAdmin):
    list_display = ["case_id", "review_context", "patient_age", "created_at"]


@admin.register(ClinicalDocument)
class ClinicalDocumentAdmin(admin.ModelAdmin):
    list_display = ["pk", "case", "uploaded_at"]

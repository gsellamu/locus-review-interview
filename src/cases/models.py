from django.db import models


class Case(models.Model):
    case_id = models.CharField(max_length=64, primary_key=True)
    created_at = models.DateTimeField(auto_now_add=True)
    patient_age = models.IntegerField(null=True, blank=True)
    review_context = models.CharField(
        max_length=32,
        choices=[("INITIAL", "Initial"), ("CONCURRENT", "Concurrent review")],
        default="INITIAL",
    )

    def __str__(self) -> str:
        return self.case_id


class ClinicalDocument(models.Model):
    case = models.ForeignKey(Case, related_name="documents", on_delete=models.CASCADE)
    text = models.TextField()
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"Document for {self.case_id} @ {self.uploaded_at}"

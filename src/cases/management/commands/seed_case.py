import argparse
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from cases.models import Case, ClinicalDocument


class Command(BaseCommand):
    help = "Create a Case and ClinicalDocument from a fixture note file."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("path", type=str, help="Path to the clinical note text file")
        parser.add_argument("--case-id", required=True, help="Case ID to create or update")
        parser.add_argument("--patient-age", type=int, default=None, help="Patient age (optional)")
        parser.add_argument(
            "--review-context",
            choices=["INITIAL", "CONCURRENT"],
            default="INITIAL",
        )

    def handle(self, *args: object, **options: object) -> None:
        note_path = Path(str(options["path"]))
        if not note_path.exists():
            raise CommandError(f"File not found: {note_path}")

        text = note_path.read_text()
        case_id = str(options["case_id"])

        case, created = Case.objects.get_or_create(
            case_id=case_id,
            defaults={
                "patient_age": options["patient_age"],
                "review_context": options["review_context"],
            },
        )
        if not created:
            case.patient_age = options["patient_age"]
            case.review_context = options["review_context"]
            case.save(update_fields=["patient_age", "review_context"])

        # Overwrite the most-recent document so re-running `make setup` is idempotent.
        existing = case.documents.order_by("-pk").first()
        if existing:
            existing.text = text
            existing.save(update_fields=["text"])
            doc = existing
        else:
            doc = ClinicalDocument.objects.create(case=case, text=text)

        action = "Created" if created else "Updated"
        self.stdout.write(
            self.style.SUCCESS(
                f"{action} case '{case_id}' with document #{doc.pk} ({len(text)} chars)"
            )
        )

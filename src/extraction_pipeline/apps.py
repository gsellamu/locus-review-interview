from django.apps import AppConfig


class ExtractionPipelineConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "extraction_pipeline"

    def ready(self) -> None:
        import extraction_pipeline.extraction.modules  # noqa: F401 — triggers @register_module decorators

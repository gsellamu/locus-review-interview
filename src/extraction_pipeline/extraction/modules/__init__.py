# Import each module file to trigger @register_module decoration at app-ready time.
from extraction_pipeline.extraction.modules import (  # noqa: F401
    homicidality,
    psychosis_aggression,
    self_care_judgment,
    self_harm_history,
    suicidality,
)

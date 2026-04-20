import logging


class LocusFormatter(logging.Formatter):
    """Includes extraction_run_id / evaluation_run_id when bound via LoggerAdapter."""

    def format(self, record: logging.LogRecord) -> str:
        parts = []
        if hasattr(record, "extraction_run_id"):
            parts.append(f"extraction_run={record.extraction_run_id}")
        if hasattr(record, "evaluation_run_id"):
            parts.append(f"evaluation_run={record.evaluation_run_id}")
        if parts:
            record.msg = f"[{' '.join(parts)}] {record.msg}"
        return super().format(record)

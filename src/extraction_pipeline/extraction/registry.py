from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from extraction_pipeline.extraction.base import BaseExtractionModule

_MODULE_REGISTRY: dict[str, type[BaseExtractionModule]] = {}


def register_module(cls: type[BaseExtractionModule]) -> type[BaseExtractionModule]:
    if cls.module_id in _MODULE_REGISTRY:
        raise ValueError(f"Duplicate module_id: {cls.module_id!r}")
    _MODULE_REGISTRY[cls.module_id] = cls
    return cls


def get_module(module_id: str) -> type[BaseExtractionModule]:
    try:
        return _MODULE_REGISTRY[module_id]
    except KeyError as err:
        raise KeyError(f"No module registered with id {module_id!r}") from err


def all_modules() -> list[type[BaseExtractionModule]]:
    return list(_MODULE_REGISTRY.values())

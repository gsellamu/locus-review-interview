from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from review_enablement.evaluation.base import BaseEvaluator

_EVALUATOR_REGISTRY: dict[str, type[BaseEvaluator]] = {}


def register_evaluator(*criterion_codes: str):
    """Exact-match decorator. One class may handle many codes; each code has one evaluator."""

    def _wrap(cls: type[BaseEvaluator]) -> type[BaseEvaluator]:
        for code in criterion_codes:
            if code in _EVALUATOR_REGISTRY:
                raise ValueError(
                    f"Duplicate evaluator for criterion '{code}': "
                    f"already registered to {_EVALUATOR_REGISTRY[code].__name__}"
                )
            _EVALUATOR_REGISTRY[code] = cls
        return cls

    return _wrap


def get_evaluator(criterion_code: str) -> type[BaseEvaluator] | None:
    return _EVALUATOR_REGISTRY.get(criterion_code)


def all_evaluators() -> list[type[BaseEvaluator]]:
    return list(set(_EVALUATOR_REGISTRY.values()))

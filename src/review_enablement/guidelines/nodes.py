from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class CriteriaNodeDef:
    code: str
    text: str
    kind: Literal["criterion", "group"]
    op: Literal["AND", "OR"] | None = None
    min_required: int | None = None
    children: tuple[CriteriaNodeDef, ...] = field(default_factory=tuple)

    @property
    def is_criterion(self) -> bool:
        return self.kind == "criterion"

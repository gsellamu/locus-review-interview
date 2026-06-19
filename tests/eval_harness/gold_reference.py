"""Gold-reference ROH score table.

Derived from the *real* RiskOfHarmScorer by enumerating every combination of the
seven criteria over {MET, NOT_MET, INSUFFICIENT_INFO} and grouping by resulting
score. This is the authoritative "given these criteria conditions → this score"
table (scores 1..5 plus None), including the condition *variations* that map to
each score (the "similarity" grouping: different criteria patterns, same risk).

It is used two ways:
  1. As an add-on guidance/validation input — confirm a note's predicted score is
     consistent with the canonical pattern for that score, and surface the gold
     band (1..5) for HITL prioritization.
  2. As a human-readable reference artifact (gold_reference.md / .json).

    python -m tests.eval_harness.gold_reference   # writes the artifacts
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from tests.eval_harness.bootstrap import ensure_django

CRITERIA = ["ROH-1", "ROH-2", "ROH-3", "ROH-4", "ROH-5", "ROH-6", "ROH-7"]
STATES = ["MET", "NOT_MET", "INSUFFICIENT_INFO"]


def _score_of(combo: dict[str, str]) -> int | None:
    from review_enablement.scoring.roh import RiskOfHarmScorer

    return RiskOfHarmScorer().score(combo).score


def build_gold_reference() -> dict:
    """Enumerate all 3^7 criteria combinations and group by score."""
    from review_enablement.scoring.roh import _DECISIVE_CRITERIA, SCORING_RULES

    buckets: dict[str, dict] = {}
    for values in itertools.product(STATES, repeat=len(CRITERIA)):
        combo = dict(zip(CRITERIA, values, strict=True))
        score = _score_of(combo)
        key = "None" if score is None else str(score)
        bucket = buckets.setdefault(key, {"count": 0, "patterns": set()})
        bucket["count"] += 1
        not_met = tuple(c for c in CRITERIA if combo[c] == "NOT_MET")
        insf = tuple(c for c in CRITERIA if combo[c] == "INSUFFICIENT_INFO")
        bucket["patterns"].add((not_met, insf))

    # Human-readable score band labels.
    band_labels = {
        "1": "Minimal / low risk",
        "2": "Mild — impaired judgment without active risk",
        "3": "Moderate — recent aggression or self-care deficit",
        "4": "Serious — active SI or clear HI",
        "5": "Extreme — attempt/imminent danger or uncontrolled command hallucinations",
        "None": "Indeterminate — decisive criterion INSUFFICIENT_INFO or no rule matched",
    }

    table = []
    for key in ["5", "4", "3", "2", "1", "None"]:
        b = buckets.get(key, {"count": 0, "patterns": set()})
        # Representative minimal patterns: fewest flagged criteria first.
        patterns = sorted(b["patterns"], key=lambda p: (len(p[0]) + len(p[1])))
        examples = [
            {"not_met": list(nm), "insufficient_info": list(ii)}
            for nm, ii in patterns[:6]
        ]
        table.append({
            "score": None if key == "None" else int(key),
            "band": band_labels[key],
            "combination_count": b["count"],
            "distinct_condition_variations": len(b["patterns"]),
            "representative_patterns": examples,
        })

    rules = [{"score": s, "rule": name} for s, name, _ in SCORING_RULES]
    return {
        "criteria": CRITERIA,
        "states": STATES,
        "decisive_criteria": sorted(_DECISIVE_CRITERIA),
        "scoring_rules": rules,
        "score_table": table,
        "note": (
            "Gold reference derived from the live RiskOfHarmScorer. "
            "'distinct_condition_variations' = number of different criteria patterns "
            "that map to the same score (the similarity grouping)."
        ),
    }


def expected_band(criteria: dict[str, str]) -> int | None:
    """Gold-reference score for a given criteria pattern (the scorer is truth)."""
    return _score_of(criteria)


def render_markdown(gold: dict) -> str:
    lines = ["# ROH Gold-Reference Score Table", ""]
    lines.append(f"Decisive criteria: `{', '.join(gold['decisive_criteria'])}`  ")
    lines.append("(INSUFFICIENT_INFO on any decisive criterion ⇒ score = None.)")
    lines.append("")
    lines.append("| Score | Band | Variations | Representative pattern (NOT_MET / INSUFF) |")
    lines.append("|---|---|---|---|")
    for row in gold["score_table"]:
        ex = row["representative_patterns"][0] if row["representative_patterns"] else {}
        nm = ", ".join(ex.get("not_met", [])) or "—"
        ii = ", ".join(ex.get("insufficient_info", [])) or "—"
        score = "None" if row["score"] is None else row["score"]
        lines.append(
            f"| {score} | {row['band']} | {row['distinct_condition_variations']} | "
            f"NOT_MET: {nm}; INSUFF: {ii} |"
        )
    lines.append("")
    lines.append("## Scoring rules (severity-ordered, first match wins)")
    for r in gold["scoring_rules"]:
        lines.append(f"- **{r['score']}** — {r['rule']}")
    lines.append("")
    return "\n".join(lines)


def write_gold_reference(out_dir: Path) -> dict[str, Path]:
    ensure_django()
    out_dir.mkdir(parents=True, exist_ok=True)
    gold = build_gold_reference()
    json_path = out_dir / "gold_reference.json"
    md_path = out_dir / "gold_reference.md"
    json_path.write_text(json.dumps(gold, indent=2) + "\n")
    md_path.write_text(render_markdown(gold))
    return {"json": json_path, "md": md_path}


def load_gold_reference(out_dir: Path) -> dict | None:
    path = out_dir / "gold_reference.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def main(argv: list[str] | None = None) -> int:
    from tests.eval_harness.dataset import DATASET_DIR

    paths = write_gold_reference(DATASET_DIR)
    gold = build_gold_reference()
    print("Gold-reference score table:")
    for row in gold["score_table"]:
        score = "None" if row["score"] is None else row["score"]
        print(f"  score {score:>4}: {row['combination_count']:>5} combos, "
              f"{row['distinct_condition_variations']:>4} variations — {row['band']}")
    for label, path in paths.items():
        print(f"  {label} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

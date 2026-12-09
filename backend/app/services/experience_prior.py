"""Experience -> proficiency prior at serving time (component 5, part 1).

P(level | months of experience with a skill) comes from
ml/train_experience_prior.py: a monotone ordinal logit learned from 55k
LinkedIn postings (years required vs seniority level), chosen on validation
log loss among models where more experience never lowers P(level >= L).

* `distribution(months)`: the full prior, used by the Bayesian fusion with
  test answers (app.services.irt.fuse).
* `display_level(months)`: the ordinal median, shown as "From experience".
  None months gives None ("Experience not set"), never a silent beginner.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[2] / "ml" / "artifacts" / "experience_prior_v1.json"
LEVELS = ("beginner", "intermediate", "advanced", "expert")


@lru_cache(maxsize=1)
def _load() -> dict | None:
    if not ARTIFACT.exists():
        return None
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def available() -> bool:
    return _load() is not None


def distribution(months: float | None) -> list[float] | None:
    """P(beginner..expert | months). Unknown experience gives the population
    prior (wide); None only if the artifact is missing."""
    art = _load()
    if art is None:
        return None
    if months is None:
        return list(art["not_set_prior"])
    table = art["p_level_by_month"]
    m = int(round(min(max(float(months), 0.0), art["max_months"])))
    return list(table[m])


def display_level(months: float | None) -> str | None:
    """Ordinal median level for the given experience; None when not set."""
    if months is None:
        return None
    dist = distribution(months)
    if dist is None:
        return None
    acc = 0.0
    for level, p in zip(LEVELS, dist):
        acc += p
        if acc >= 0.5:
            return level
    return LEVELS[-1]


def bands() -> dict | None:
    art = _load()
    return None if art is None else art.get("median_bands_months")

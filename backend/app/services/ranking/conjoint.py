"""Conjoint part-worths at serving time (component 3).

Part A (job seekers): utility of a job offer from location, work mode,
salary relative to the seeker's expectation and job type (by career stage)
-> P(apply rather than skip) against the "Neither" option.
Part B (recruiters): utility of a candidate from the evidence for the main
and secondary skills, the test score on the main skill and the career stage
for the role -> P(shortlist rather than neither).

Coefficients come from ml/artifacts/conjoint_preferences_v1.json (fitted by
ml/conjoint_fit.py, model chosen on holdout hit rate). The current artifact
was fitted on the SYNTHETIC responses (see ml/data/conjoint/README_SYNTHETIC.md):
`provenance()` says so and the UI labels preference scores accordingly
until real survey data replaces it.

For the mixed logit, P(apply) is averaged over the estimated preference
distribution (fixed Halton draws), not computed at the mean coefficients.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ARTIFACT = Path(__file__).resolve().parents[3] / "ml" / "artifacts" / "conjoint_preferences_v1.json"
# design range of the salary attribute (job salary / expected): -20% .. +40%
SALARY_LOG_MIN, SALARY_LOG_MAX = math.log(0.8), math.log(1.4)
STAGE_A = {"student_final": "final_year", "student_early": "earlier_year", "fresher": "recent_grad",
           "experienced": "professional", "unknown": "final_year"}
N_DRAWS = 256


@lru_cache(maxsize=1)
def _load() -> dict | None:
    if not ARTIFACT.exists():
        return None
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def available() -> bool:
    return _load() is not None


def provenance() -> str | None:
    art = _load()
    return None if art is None else art.get("provenance")


@lru_cache(maxsize=2)
def _draws(part: str) -> tuple[list[str], np.ndarray]:
    """Coefficient draws [N_DRAWS, K] (mean only for fixed-coefficient models)."""
    from scipy.stats import norm, qmc

    p = _load()["parts"][part]
    names = list(p["coefficients"])
    mean = np.array([p["coefficients"][n] for n in names])
    sd = p.get("random_sd") or {}
    if not sd:
        return names, mean[None, :]
    idx = [names.index(n) for n in sd]
    u = qmc.Halton(d=len(idx), scramble=True, seed=7).random(N_DRAWS)
    z = norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    draws = np.tile(mean, (N_DRAWS, 1))
    draws[:, idx] += z * np.array([sd[n] for n in sd])
    return names, draws


def _prob(part: str, features: dict[str, float], none_features: dict[str, float]) -> float:
    names, draws = _draws(part)
    x = np.array([features.get(n, 0.0) for n in names])
    x0 = np.array([none_features.get(n, 0.0) for n in names])
    v, v0 = draws @ x, draws @ x0
    return float(np.mean(1.0 / (1.0 + np.exp(v0 - v))))


def _utility_terms(part: str, features: dict[str, float]) -> dict[str, float]:
    """Mean-coefficient contribution of each active feature (for explanations)."""
    coef = _load()["parts"][part]["coefficients"]
    return {n: round(coef[n] * v, 4) for n, v in features.items() if n in coef and v}


# ---------------------------------------------------------------------------
# Part A: seeker preference for a job
# ---------------------------------------------------------------------------
def seeker_features(*, location_match: str, work_mode: str, salary_log_ratio: float | None,
                    employment_type: str, stage: str) -> dict[str, float]:
    """location_match: preferred_city | same_state | other_state;
    work_mode: onsite | hybrid | remote; employment_type: full_time | internship | contract
    (part-time/temporary are treated as contract: fixed-term, non-standard work);
    salary_log_ratio: log(job / expected), clipped to the range respondents saw."""
    s = STAGE_A.get(stage, "final_year")
    emp = employment_type if employment_type in ("full_time", "internship", "contract") else "contract"
    f: dict[str, float] = {}
    if location_match in ("same_state", "other_state"):
        f[f"location={location_match}"] = 1.0
    if work_mode in ("hybrid", "remote"):
        f[f"work_mode={work_mode}"] = 1.0
    if emp != "full_time":
        f[f"employment_type={emp}"] = 1.0
        if s != "final_year":
            f[f"employment_type={emp}|{s}"] = 1.0
    if salary_log_ratio is not None:
        f["salary_log"] = float(min(SALARY_LOG_MAX, max(SALARY_LOG_MIN, salary_log_ratio)))
    return f


def p_apply(features: dict[str, float]) -> float | None:
    if _load() is None:
        return None
    return _prob("A", features, {"none": 1.0})


def seeker_terms(features: dict[str, float]) -> dict[str, float] | None:
    return None if _load() is None else _utility_terms("A", features)


# ---------------------------------------------------------------------------
# Part B: recruiter preference for a candidate
# ---------------------------------------------------------------------------
PRIMARY_LEVELS = ("verified_above", "verified_at", "verified_below", "exp_at", "exp_below", "not_set", "missing")
SECONDARY_LEVELS = ("verified_at_or_above", "unverified", "missing")


def primary_partworth(category: str) -> float:
    coef = _load()["parts"]["B"]["coefficients"]
    return 0.0 if category == "verified_above" else float(coef.get(f"primary_skill={category}", 0.0))


def secondary_partworth(category: str) -> float:
    coef = _load()["parts"]["B"]["coefficients"]
    return 0.0 if category == "verified_at_or_above" else float(coef.get(f"secondary_skill={category}", 0.0))


def test_partworth(level: str) -> float:
    """high (reference) | moderate | none (no test: not coded, its effect is in the verified categories)."""
    coef = _load()["parts"]["B"]["coefficients"]
    return float(coef.get("test_performance=moderate", 0.0)) if level == "moderate" else 0.0


def stage_partworth(stage: str, context: str) -> float:
    coef = _load()["parts"]["B"]["coefficients"]
    return 0.0 if stage == "final_year_student" else float(coef.get(f"stage={stage}|{context}", 0.0))


def none_utility(context: str) -> float:
    return float(_load()["parts"]["B"]["coefficients"].get(f"none|{context}", 0.0))


def p_shortlist(features: dict[str, float], context: str) -> float:
    """P(recruiter shortlists this candidate rather than neither).

    `features` may hold expected (fractional) indicators: e.g. 0.7 x
    verified_at + 0.3 x verified_below when the posterior is split. The
    probability is averaged over the coefficient distribution when the
    fitted model has random coefficients."""
    return _prob("B", features, {f"none|{context}": 1.0})


def recruiter_terms(features: dict[str, float]) -> dict[str, float]:
    return _utility_terms("B", features)

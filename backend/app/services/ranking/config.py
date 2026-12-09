"""Admin configuration for external (Adzuna) ranking, limited to the agreed criteria.

Defaults are the learned models unchanged (every multiplier 1.0). An admin
may rescale or switch off (0) a criterion's learned contribution; they cannot
add factors, because only the keys below are accepted.

* fit side (EG-NAM terms, additive on the logit): skills, resume_text_fit,
  education, experience, graduation_year, career_stage_fit, eligibility_gate.
  A learned pairwise term is scaled by the mean of its two criteria.
* preference side (conjoint utility terms): location, salary, work_mode,
  job_type.
* use_preference: combine P(fit) with P(apply); off = rank by P(fit) alone.
* strong_fit_threshold: override of the validation-chosen cut-off (None = learned).

Stored in system_config under EXTERNAL_RANKING_KEY.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.models.ops import SystemConfig

EXTERNAL_RANKING_KEY = "external_ranking_config"
FIT_CRITERIA = ("skills", "resume_text_fit", "education", "experience", "graduation_year", "career_stage_fit",
                "eligibility_gate")
PREFERENCE_CRITERIA = ("location", "salary", "work_mode", "job_type")
MAX_MULTIPLIER = 3.0

DEFAULT_CONFIG: dict[str, Any] = {
    "fit_multipliers": {k: 1.0 for k in FIT_CRITERIA},
    "preference_multipliers": {k: 1.0 for k in PREFERENCE_CRITERIA},
    "use_preference": True,
    "strong_fit_threshold": None,
}


def validate(raw: Any) -> dict[str, Any]:
    """Merge onto defaults; reject unknown criteria and out-of-range values."""
    if not isinstance(raw, dict):
        raise ValueError("config must be an object")
    unknown = set(raw) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    for group, allowed in (("fit_multipliers", FIT_CRITERIA), ("preference_multipliers", PREFERENCE_CRITERIA)):
        vals = raw.get(group) or {}
        if not isinstance(vals, dict):
            raise ValueError(f"{group} must be an object")
        bad = set(vals) - set(allowed)
        if bad:
            raise ValueError(f"{group}: only the agreed criteria are configurable ({', '.join(allowed)}); "
                             f"got {', '.join(sorted(bad))}")
        for k, v in vals.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{group}.{k} must be a number") from None
            if not 0.0 <= f <= MAX_MULTIPLIER:
                raise ValueError(f"{group}.{k} must be between 0 and {MAX_MULTIPLIER}")
            out[group][k] = f
    if "use_preference" in raw:
        out["use_preference"] = bool(raw["use_preference"])
    thr = raw.get("strong_fit_threshold")
    if thr is not None:
        thr = float(thr)
        if not 0.0 < thr < 1.0:
            raise ValueError("strong_fit_threshold must be between 0 and 1")
    out["strong_fit_threshold"] = thr
    return out


def get(db: Session | None) -> dict[str, Any]:
    if db is None:
        return validate({})
    row = db.get(SystemConfig, EXTERNAL_RANKING_KEY)
    if row is None or not isinstance(row.value, dict):
        return validate({})
    try:
        return validate(row.value)
    except ValueError:
        return validate({})  # a bad stored value never breaks ranking


def set_config(db: Session, raw: Any, user_id=None) -> dict[str, Any]:
    value = validate(raw)
    row = db.get(SystemConfig, EXTERNAL_RANKING_KEY)
    if row is None:
        row = SystemConfig(key=EXTERNAL_RANKING_KEY, value=value)
        db.add(row)
    else:
        row.value = value
    row.description = "External (Adzuna) ranking: multipliers on learned criteria (1.0 = as learned)"
    row.updated_by_user_id = user_id
    row.updated_at = datetime.now(timezone.utc)
    db.commit()
    return value

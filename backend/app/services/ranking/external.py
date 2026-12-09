"""Ranking of external (Adzuna) jobs for a seeker — on the agreed criteria only.

    match = P(fit | criteria)  x  P(apply | preferences)

* P(fit): the EG-NAM criteria ranker (component 1) on skills from the resume
  and profile, resume-job text fit, education, professional experience,
  graduation year and the job's level (component 2), calibrated on validation.
* P(apply): the seekers' conjoint model (component 3) on location (against
  the seeker's preferred locations), salary (against their expected range,
  converted to one currency), work mode and job type (by career stage).

No other signal enters: not the job's age, applicant count, company, the DCN
(M2) or bandit (M4) outputs. "Strong match" = P(fit) at or above the cut-off
chosen on validation data AND P(apply) >= 1/2 (more likely to apply than to
skip, the model's natural decision boundary).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.services import criteria_features as cf
from app.services.ranking import config as rconfig
from app.services.ranking import conjoint

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models.profile import Profile

log = logging.getLogger(__name__)
ARTIFACTS = Path(__file__).resolve().parents[3] / "ml" / "artifacts"
# served fit model: v2 = LightGBM LambdaRank chosen on validation over every
# candidate (ml/reports/criteria_ranker_selection.json); v1 = EG-NAM, used
# only when v2 is absent.
FIT2_JSON = ARTIFACTS / "criteria_ranker_v2.json"
FIT2_LGB = ARTIFACTS / "criteria_ranker_v2_lgbm.txt"
FIT_JSON = ARTIFACTS / "criteria_ranker_v1.json"
FIT_PT = ARTIFACTS / "criteria_ranker_v1.pt"


# ---------------------------------------------------------------------------
# P(fit): EG-NAM ensemble
# ---------------------------------------------------------------------------
class _FitModel:
    def __init__(self) -> None:
        import torch

        from app.services.ranking.nam import EGNAM

        meta = json.loads(FIT_JSON.read_text(encoding="utf-8"))
        blob = torch.load(FIT_PT, map_location="cpu", weights_only=False)
        self.names: list[str] = blob["names"]
        self.pairs = [tuple(p) for p in blob["pairs"]]
        self.mu = np.asarray(blob["mu"], dtype=np.float32)
        self.sd = np.asarray(blob["sd"], dtype=np.float32)
        self.models = []
        for sd in blob["state_dicts"]:
            m = EGNAM(self.names, self.pairs, blob["hp"])
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)
        self.meta = meta
        self.T, self.c = float(meta["temperature"]), float(meta["shift"])
        self.threshold = float(meta["strong_match_threshold"])
        self.criterion_of = dict(meta["criterion_of_feature"])
        self.term_names = self.models[0].term_names()

    def term_criterion(self, term: str) -> str:
        if term.startswith("gate:"):
            return "eligibility_gate"
        if " x " in term:
            return "interaction"
        return self.criterion_of.get(term, "other")

    def predict(self, feats: list[cf.CriteriaFeatures], multipliers: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """(calibrated P(fit) [n], per-term contributions [n, terms])."""
        import torch

        raw = np.asarray([f.vector() for f in feats], dtype=np.float32)
        x = (raw - self.mu) / self.sd
        with torch.no_grad():
            X, R = torch.tensor(x), torch.tensor(raw)
            outs = [m(X, R) for m in self.models]
            bias = float(np.mean([float(m.bias) for m in self.models]))
            terms = np.mean([t.numpy() for _, t in outs], axis=0)
        scale = np.ones(terms.shape[1], dtype=np.float32)
        for j, name in enumerate(self.term_names):
            crit = self.term_criterion(name)
            if crit == "interaction":
                a, b = name.split(" x ")
                scale[j] = 0.5 * (multipliers.get(self.criterion_of.get(a, ""), 1.0)
                                  + multipliers.get(self.criterion_of.get(b, ""), 1.0))
            else:
                scale[j] = multipliers.get(crit, 1.0)
        terms = terms * scale[None, :]
        logit = bias + terms.sum(1)
        return 1.0 / (1.0 + np.exp(-(self.T * logit + self.c))), terms


class _LgbmFitModel:
    """LightGBM LambdaRank + Platt scaling. Explanations are TreeSHAP
    contributions per feature (they sum exactly to the raw score), so scaling
    a criterion's contributions by its admin multiplier leaves 1.0 = learned."""

    def __init__(self) -> None:
        import lightgbm as lgb

        meta = json.loads(FIT2_JSON.read_text(encoding="utf-8"))
        self.meta = meta
        self.booster = lgb.Booster(model_file=str(FIT2_LGB))
        self.names: list[str] = meta["names"]
        self.mu = np.asarray(meta["mu"], dtype=np.float64)
        self.sd = np.asarray(meta["sd"], dtype=np.float64)
        self.a, self.b = float(meta["platt_a"]), float(meta["platt_b"])
        self.threshold = float(meta["strong_match_threshold"])
        self.criterion_of = dict(meta["criterion_of_feature"])
        self.term_names = list(self.names)

    def term_criterion(self, term: str) -> str:
        return self.criterion_of.get(term, "other")

    def predict(self, feats: list[cf.CriteriaFeatures], multipliers: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray([f.vector() for f in feats], dtype=np.float64)
        x = (raw - self.mu) / self.sd
        contrib = self.booster.predict(x, pred_contrib=True)
        bias, terms = contrib[:, -1], contrib[:, :-1]
        scale = np.asarray([multipliers.get(self.term_criterion(n), 1.0) for n in self.names])
        terms = terms * scale[None, :]
        score = bias + terms.sum(1)
        return 1.0 / (1.0 + np.exp(-(self.a * score + self.b))), terms


@lru_cache(maxsize=1)
def _fit_model() -> "_LgbmFitModel | _FitModel | None":
    candidates = []
    if FIT2_JSON.exists() and FIT2_LGB.exists():
        candidates.append(_LgbmFitModel)
    if FIT_JSON.exists() and FIT_PT.exists():
        candidates.append(_FitModel)
    for cls in candidates:
        try:
            return cls()
        except Exception:  # noqa: BLE001 - a broken artifact must not take recommendations down
            log.exception("criteria ranker artifact could not be loaded (%s)", cls.__name__)
    return None


def served_meta() -> dict | None:
    """Manifest of the fit model actually served (None when none is installed)."""
    m = _fit_model()
    return None if m is None else m.meta


def served_criteria() -> list[str]:
    """Fit criteria the served model actually uses (admin shows only these)."""
    m = _fit_model()
    if m is None:
        return list(rconfig.FIT_CRITERIA)
    used = {m.term_criterion(t) for t in m.term_names}
    return [c for c in rconfig.FIT_CRITERIA if c in used]


def available() -> bool:
    return _fit_model() is not None


# ---------------------------------------------------------------------------
# candidate side
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    text: str
    skills: set[str]
    years: float | None
    graduation: int | None
    degree: int | None
    stage: str
    location: str | None
    preferred_locations: list[str]
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    work_modes: list[str] = field(default_factory=list)
    job_types: list[str] = field(default_factory=list)


def candidate_from_profile(profile: "Profile") -> Candidate:
    from app.services.experience import summarize_profile

    years = profile.years_of_experience
    if profile.work_experience or getattr(profile, "experience_rows", None):
        years = summarize_profile(profile).professional_years
    skills = {ps.skill.name.lower() for ps in (profile.skills or []) if ps.skill is not None}
    text = profile.raw_resume_text or _profile_text(profile)
    skills |= set(cf.skills_in(text))
    degree = cf.EDUCATION_RANK.get(profile.education_level or "") or cf.candidate_degree_rank(text)
    grad = profile.graduation_year or cf.graduation_year(text)
    return Candidate(
        text=text, skills=skills, years=years, graduation=grad, degree=degree,
        stage=cf.career_stage(grad, years), location=profile.location,
        preferred_locations=list(profile.preferred_locations or []),
        salary_min=profile.expected_salary_min, salary_max=profile.expected_salary_max,
        salary_currency=profile.expected_salary_currency,
        work_modes=list(profile.preferred_work_modes or ([profile.preferred_work_mode.value]
                                                         if profile.preferred_work_mode else [])),
        job_types=list(profile.preferred_employment_types or []),
    )


def _profile_text(profile: "Profile") -> str:
    parts = [profile.headline or "", profile.bio or ""]
    parts += [f"{ps.skill.name}" for ps in (profile.skills or []) if ps.skill is not None]
    for w in profile.work_experience or []:
        if isinstance(w, dict):
            parts.append(" ".join(str(w.get(k) or "") for k in ("title", "company", "start_date", "end_date", "description")))
    for e in profile.education or []:
        if isinstance(e, dict):
            parts.append(" ".join(str(e.get(k) or "") for k in ("degree", "field_of_study", "institution", "year", "end_year")))
    return "\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# preference side
# ---------------------------------------------------------------------------
def _location_match(cand: Candidate, posting: dict) -> str | None:
    from app.services import location as loc

    if posting.get("is_remote"):
        return "preferred_city"
    places = [p for p in cand.preferred_locations if p] or ([cand.location] if cand.location else [])
    if not places:
        return None
    job_loc = posting.get("location") or ""
    if any(loc.same_city(p, job_loc) for p in places):
        return "preferred_city"
    if any(loc.same_region(p, job_loc) for p in places):
        return "same_state"
    return "other_state"


def _work_mode(posting: dict) -> str:
    if posting.get("is_remote"):
        return "remote"
    return "hybrid" if "hybrid" in (posting.get("description") or "").lower() else "onsite"


def _salary_log_ratio(cand: Candidate, posting: dict) -> float | None:
    from app.services.embeddings import to_usd

    exp_vals = [v for v in (cand.salary_min, cand.salary_max) if v]
    job_vals = [v for v in (posting.get("salary_min"), posting.get("salary_max")) if v]
    if not exp_vals or not job_vals:
        return None
    exp_usd = to_usd(sum(exp_vals) / len(exp_vals), cand.salary_currency)
    job_usd = to_usd(sum(job_vals) / len(job_vals), posting.get("currency"))
    if not exp_usd or not job_usd:
        return None
    return math.log(job_usd / exp_usd)


def preference_features(cand: Candidate, posting: dict, multipliers: dict[str, float]) -> dict[str, float]:
    match = _location_match(cand, posting)
    feats = conjoint.seeker_features(
        location_match=match or "preferred_city", work_mode=_work_mode(posting),
        salary_log_ratio=_salary_log_ratio(cand, posting),
        employment_type=getattr(posting.get("employment_type"), "value", posting.get("employment_type")) or "full_time",
        stage=cand.stage,
    )
    if match is None:  # no location stated: no information -> each level equally likely
        feats.pop("location=same_state", None)
        feats.pop("location=other_state", None)
        feats["location=same_state"] = feats["location=other_state"] = 1.0 / 3
    group = {"location": "location", "work_mode": "work_mode", "salary_log": "salary", "employment_type": "job_type"}
    for k in list(feats):
        crit = group.get(k.split("=")[0].split("|")[0])
        if crit:
            feats[k] *= multipliers.get(crit, 1.0)
    return feats


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------
@dataclass
class ExternalScore:
    index: int
    p_fit: float | None
    p_apply: float | None
    match: float                          # 0-100
    strong: bool
    fit_by_criterion: dict[str, float]    # logit points
    preference_terms: dict[str, float]
    text_fit: float | None = None         # cross-encoder probability (resume <-> job)
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)   # required by the job, not on the profile
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "index"}


def _job_level_probs(postings: list[dict]) -> list[list[float] | None]:
    from app.services import job_level

    probs = job_level.predict_proba([(p.get("title") or "", p.get("description") or "") for p in postings])
    if probs is None:
        return [None] * len(postings)
    return [[float(v) for v in row] for row in probs]


def _text_fit(cand: Candidate, postings: list[dict]) -> list[float]:
    from app.services.cross_encoder import get_cross_encoder

    pairs = [(cand.text[:6000] or " ", f"{p.get('title') or ''}\n{p.get('description') or ''}"[:6000]) for p in postings]
    _logits, probs = get_cross_encoder().score_pairs_detailed(pairs)
    return [float(v) for v in probs]


def posting_from_job(job: Any) -> dict:
    """A stored (ingested) external job in the posting shape rank_external
    reads, so a stored Adzuna job scores exactly like a live one."""
    return {
        "title": job.title or "",
        "description": " ".join(p for p in (job.description, job.requirements) if p),
        "location": job.location,
        "is_remote": bool(job.is_remote),
        "salary_min": job.salary_min,
        "salary_max": job.salary_max,
        "currency": getattr(job, "salary_currency", None),
        "employment_type": job.employment_type,
    }


def rank_external(db: "Session | None", profile: "Profile", postings: list[dict]) -> list[ExternalScore]:
    """Scores for each posting (input order kept; sort by .match)."""
    if not postings:
        return []
    cfg = rconfig.get(db)
    cand = candidate_from_profile(profile)
    model = _fit_model()
    today = date.today()
    p_fit = [None] * len(postings)
    text_fit: list[float | None] = [None] * len(postings)
    terms = None
    if model is not None:
        text_fit = _text_fit(cand, postings)
        feats = [
            cf.build(candidate_text=cand.text, candidate_skills=cand.skills, job_title=p.get("title") or "",
                     job_text=p.get("description") or "", text_fit=tf, job_level_probs=lp,
                     candidate_years=cand.years, graduation=cand.graduation, candidate_degree=cand.degree,
                     reference_year=today.year)
            for p, tf, lp in zip(postings, text_fit, _job_level_probs(postings))
        ]
        probs, terms = model.predict(feats, cfg["fit_multipliers"])
        p_fit = [float(v) for v in probs]
    threshold = cfg["strong_fit_threshold"] or (model.threshold if model else None)
    out: list[ExternalScore] = []
    for i, posting in enumerate(postings):
        pf = p_fit[i]
        pa, pterms = None, {}
        if cfg["use_preference"] and conjoint.available():
            pfeat = preference_features(cand, posting, cfg["preference_multipliers"])
            pa = conjoint.p_apply(pfeat)
            pterms = conjoint.seeker_terms(pfeat) or {}
        by_crit: dict[str, float] = {}
        if terms is not None:
            for name, v in zip(model.term_names, terms[i]):
                crit = model.term_criterion(name)
                by_crit[crit] = round(by_crit.get(crit, 0.0) + float(v), 4)
        if pf is None:
            match = 0.0
        else:
            match = 100.0 * pf * (pa if pa is not None else 1.0)
        strong = bool(pf is not None and threshold is not None and pf >= threshold and (pa is None or pa >= 0.5))
        job_sk = cf.skills_in(posting.get("description") or "", posting.get("title") or "")
        matched = sorted(k for k in job_sk if k in cand.skills)
        missing = sorted(k for k, req in job_sk.items() if req and k not in cand.skills)
        notes = []
        if posting.get("salary_is_predicted"):
            notes.append("Salary is the provider's estimate")
        out.append(ExternalScore(i, None if pf is None else round(pf, 4), None if pa is None else round(pa, 4),
                                 round(match, 1), strong, by_crit, pterms,
                                 None if text_fit[i] is None else round(text_fit[i], 4), matched, missing, notes))
    return out

"""Suitability of a candidate for a NATIVE (employer-posted) job.

One function serves both sides, so a candidate sees exactly the score the
employer sees for them (`suitability`).

Model: the recruiter part of the conjoint study (component 3). For every skill
the recruiter requires, the candidate's evidence falls into the categories
recruiters traded off in the survey:

  verified_above | verified_at | verified_below   (MCQ-verified level vs required)
  exp_at | exp_below                              (experience only)
  not_set                                         (listed, no experience, not verified)
  missing

The category is not picked by a hand rule: the probabilities come from the
fused skill evidence (experience prior x IRT likelihood, component 5), so a
borderline candidate contributes partly to two categories. Required skills
form the main-skill attribute (averaged over the job's required skills), the
job's nice-to-have skills the secondary-skill attribute; the test-score
attribute (High = 7-8 of 8, Moderate = 5-6 of 8, as worded in the survey)
comes from the IRT posterior; career stage interacts with the role
(internship / entry / mid). Output: P(shortlist rather than neither), shown
0-100, with each skill's contribution.

The level a recruiter requires is `JobSkill.required_proficiency`; when not
set, the level implied by the job-level classifier (component 2), through the
same level mapping the experience prior was trained with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from app.models.enums import EmploymentType, ExperienceLevel, ProficiencyLevel
from app.services import irt
from app.services.ranking import conjoint
from app.services.skill_evidence import LEVEL_INDEX, LEVELS, evidence

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models.job import Job
    from app.models.profile import Profile

# ExperienceLevel -> LinkedIn level name -> proficiency (the experience prior's mapping)
_EXPLEVEL_TO_PROF = {
    ExperienceLevel.ENTRY: ProficiencyLevel.BEGINNER,        # Entry level
    ExperienceLevel.MID: ProficiencyLevel.INTERMEDIATE,      # Associate
    ExperienceLevel.SENIOR: ProficiencyLevel.ADVANCED,       # Mid-Senior level
    ExperienceLevel.LEAD: ProficiencyLevel.EXPERT,           # Director
    ExperienceLevel.EXECUTIVE: ProficiencyLevel.EXPERT,      # Executive
}
STAGES_B = ("final_year_student", "fresher", "exp_1_2", "exp_3_5")


@dataclass
class SkillRow:
    skill: str
    required: bool
    required_level: str
    has_skill: bool
    verified_level: str | None
    verified_score: float | None
    experience_months: int | None
    experience_level: str | None
    category: str                    # most likely evidence category
    category_probs: dict[str, float]
    contribution: float              # utility points (mean coefficients)


@dataclass
class Suitability:
    score: float                     # 0-100 = 100 x P(shortlist)
    p_shortlist: float
    context: str                     # internship | entry | mid
    stage: str
    verified_skills: list[SkillRow] = field(default_factory=list)
    unverified_skills: list[SkillRow] = field(default_factory=list)
    missing_skills: list[SkillRow] = field(default_factory=list)
    stage_contribution: float = 0.0
    model: str = "recruiter conjoint (component 3)"
    provenance: str | None = None
    # Strong-match bar for this job: P(shortlist) of a reference candidate with every
    # required skill verified at exactly the required level (an ordinary pass), no
    # nice-to-have skills, and this candidate's own career stage. The same model sets
    # the bar per job, so there is no fixed cut-off.
    reference_p_shortlist: float | None = None
    strong: bool = False

    def as_dict(self) -> dict[str, Any]:
        rows = lambda rs: [r.__dict__ for r in rs]  # noqa: E731
        return {
            "score": self.score, "p_shortlist": self.p_shortlist, "context": self.context, "stage": self.stage,
            "verified_skills": rows(self.verified_skills), "unverified_skills": rows(self.unverified_skills),
            "missing_skills": rows(self.missing_skills), "stage_contribution": self.stage_contribution,
            "model": self.model, "provenance": self.provenance,
            "reference_p_shortlist": self.reference_p_shortlist,
            "reference_score": None if self.reference_p_shortlist is None
            else round(100 * self.reference_p_shortlist, 1),
            "strong": self.strong,
        }


def role_context(job: "Job") -> str:
    if job.employment_type == EmploymentType.INTERNSHIP:
        return "internship"
    return "entry" if job.experience_level == ExperienceLevel.ENTRY else "mid"


def stage_distribution(profile: "Profile") -> dict[str, float]:
    """Career stage for the recruiter model; unknown -> spread evenly (no information)."""
    from app.services.criteria_features import career_stage
    from app.services.experience import summarize_profile

    years = profile.years_of_experience
    if profile.work_experience or getattr(profile, "experience_rows", None):
        years = summarize_profile(profile).professional_years
    stage = career_stage(profile.graduation_year, years)
    if stage in ("student_final", "student_early"):
        return {"final_year_student": 1.0}
    if stage == "fresher":
        return {"fresher": 1.0}
    if stage == "experienced":
        return {"exp_1_2": 1.0} if (years or 0) < 3 else {"exp_3_5": 1.0}
    return {s: 1.0 / len(STAGES_B) for s in STAGES_B}


def implied_required_level(job: "Job", level_probs: list[float] | None = None) -> ProficiencyLevel:
    """Level a job implies when the recruiter did not set one: ordinal median
    of the job-level classifier's distribution mapped to proficiency; else the
    posted experience level through the same mapping."""
    from app.services.job_level import LEVEL_TO_PROFICIENCY

    if level_probs:
        prof = np.zeros(4)
        for i, p in enumerate(level_probs):
            prof[LEVEL_TO_PROFICIENCY[i]] += p
        return LEVELS[int((np.cumsum(prof) >= 0.5).argmax())]
    return _EXPLEVEL_TO_PROF.get(job.experience_level, ProficiencyLevel.INTERMEDIATE)


def _p_high(row, ev, req_idx: int, assessment) -> float:
    """P(test performance would be High: 7-8 of 8) at the verified level."""
    params = irt.load_params()
    if params is not None and ev.source == "fused" and ev.level_probs is not None:
        # posterior over theta is summarised by level probs; use the attempt's theta when stored
        theta = getattr(assessment, "theta", None)
        if theta is not None and row.assessed_proficiency_level is not None:
            lvl = LEVEL_INDEX[row.assessed_proficiency_level] + 1
            return float(8 * irt.expected_fraction(theta, lvl, params) >= 6.5)
    if assessment is not None and assessment.correct_count is not None:
        q = assessment.question_count or 8
        return 1.0 if assessment.correct_count / q >= 7 / 8 else 0.0
    return 0.0


def _categories(row, required: ProficiencyLevel, db: "Session | None", assessment) -> tuple[dict[str, float], float, Any]:
    """Evidence-category probabilities for one required skill, and P(test High | verified)."""
    req = LEVEL_INDEX[required]
    if row is None:
        return {"missing": 1.0}, 0.0, None
    ev = evidence(row, db)
    if row.assessed_proficiency_level is not None:
        if ev.source == "fused" and ev.level_probs:
            p = ev.level_probs
            cats = {"verified_above": float(sum(p[req + 1:])), "verified_at": float(p[req]),
                    "verified_below": float(sum(p[:req]))}
        else:
            v = LEVEL_INDEX[row.assessed_proficiency_level]
            cats = {"verified_above": float(v > req), "verified_at": float(v == req), "verified_below": float(v < req)}
        return cats, _p_high(row, ev, req, assessment), ev
    if ev.experience_months is None:
        return {"not_set": 1.0}, 0.0, ev
    p_meet = ev.p_meets(required) if ev.p_at_least else 0.0
    return {"exp_at": float(p_meet), "exp_below": float(1.0 - p_meet)}, 0.0, ev


def reference_p_shortlist(ctx: str, n_primary: int, has_secondary: bool, stage_feats: dict[str, float]) -> float:
    """P(shortlist) of the job's reference candidate: every required skill verified
    at exactly the required level with an ordinary (not High) test result, none of
    the nice-to-have skills, and the given career stage."""
    feats: dict[str, float] = {}
    if n_primary:
        feats["primary_skill=verified_at"] = 1.0
        feats["test_performance=moderate"] = 1.0
    if has_secondary:
        feats["secondary_skill=missing"] = 1.0
    else:  # same neutral treatment the candidate gets when the job lists no nice-to-haves
        for k in conjoint.SECONDARY_LEVELS:
            if k != "verified_at_or_above":
                feats[f"secondary_skill={k}"] = 1.0 / 3
    for k, v in stage_feats.items():
        feats[k] = feats.get(k, 0.0) + v
    return conjoint.p_shortlist(feats, ctx)


def suitability(db: "Session | None", profile: "Profile", job: "Job", *,
                job_level_probs: list[float] | None = None, assessments: dict | None = None) -> Suitability | None:
    """P(shortlist) and its breakdown; None when the conjoint artifact is missing."""
    if not conjoint.available():
        return None
    ctx = role_context(job)
    own = {ps.skill_id: ps for ps in (profile.skills or [])}
    own_by_name = {ps.skill.name.lower(): ps for ps in (profile.skills or []) if ps.skill is not None}
    assessments = assessments or {}
    implied = None
    req_rows, opt_rows = [], []
    for js in job.skills or []:
        name = js.skill.name if js.skill is not None else "?"
        level = js.required_proficiency
        if level is None:
            implied = implied or implied_required_level(job, job_level_probs)
            level = implied
        mine = own.get(js.skill_id) or own_by_name.get(name.lower())
        (req_rows if js.is_required else opt_rows).append((name, level, mine))

    feats: dict[str, float] = {}
    rows_out: list[SkillRow] = []

    def add(key: str, value: float):
        if key and value:
            feats[key] = feats.get(key, 0.0) + value

    # main-skill attribute: mean over required skills (all job skills if none is marked required)
    primary = req_rows or opt_rows
    secondary = opt_rows if req_rows else []
    for name, level, mine in primary:
        assessment = assessments.get(getattr(mine, "verified_assessment_id", None)) if mine else None
        cats, p_high, ev = _categories(mine, level, db, assessment)
        w = 1.0 / len(primary)
        verified_share = sum(v for k, v in cats.items() if k.startswith("verified"))
        for k, v in cats.items():
            add("" if k == "verified_above" else f"primary_skill={k}", w * v)
        add("test_performance=moderate", w * verified_share * (1.0 - p_high))
        contribution = sum(conjoint.primary_partworth(k) * v for k, v in cats.items()) * w
        if verified_share:
            contribution += w * verified_share * (1.0 - p_high) * conjoint.test_partworth("moderate")
        rows_out.append(_row(name, True, level, mine, ev, cats, contribution))
    if secondary:
        for name, level, mine in secondary:
            if mine is None:
                cats = {"missing": 1.0}
                ev = None
            else:
                ev = evidence(mine, db)
                ok = (mine.assessed_proficiency_level is not None
                      and LEVEL_INDEX[mine.assessed_proficiency_level] >= LEVEL_INDEX[level])
                cats = {"verified_at_or_above": 1.0} if ok else {"unverified": 1.0}
            w = 1.0 / len(secondary)
            for k, v in cats.items():
                add("" if k == "verified_at_or_above" else f"secondary_skill={k}", w * v)
            contribution = sum(conjoint.secondary_partworth(k) * v for k, v in cats.items()) * w
            rows_out.append(_row(name, False, level, mine, ev, cats, contribution))
    else:
        # no nice-to-have skills listed: attribute not applicable -> neutral (each level equally likely)
        for k in conjoint.SECONDARY_LEVELS:
            add("" if k == "verified_at_or_above" else f"secondary_skill={k}", 1.0 / 3)

    stages = stage_distribution(profile)
    stage_contrib = 0.0
    stage_feats: dict[str, float] = {}
    for st, p in stages.items():
        if st != "final_year_student":
            add(f"stage={st}|{ctx}", p)
            stage_feats[f"stage={st}|{ctx}"] = stage_feats.get(f"stage={st}|{ctx}", 0.0) + p
        stage_contrib += p * conjoint.stage_partworth(st, ctx)

    p = conjoint.p_shortlist(feats, ctx)
    p_ref = reference_p_shortlist(ctx, len(primary), bool(secondary), stage_feats) if primary else None
    out = Suitability(score=round(100 * p, 1), p_shortlist=round(p, 4), context=ctx,
                      stage=max(stages, key=stages.get) if len(stages) == 1 else "unknown",
                      stage_contribution=round(stage_contrib, 4), provenance=conjoint.provenance(),
                      reference_p_shortlist=None if p_ref is None else round(p_ref, 4),
                      # a job that lists no skills has nothing to verify against: never "strong"
                      strong=p_ref is not None and p >= p_ref - 1e-9)
    for r in rows_out:
        if not r.has_skill:
            out.missing_skills.append(r)
        elif r.verified_level is not None:
            out.verified_skills.append(r)
        else:
            out.unverified_skills.append(r)
    return out


def _row(name, required, level, mine, ev, cats, contribution) -> SkillRow:
    return SkillRow(
        skill=name, required=required, required_level=level.value, has_skill=mine is not None,
        verified_level=mine.assessed_proficiency_level.value if mine is not None and mine.assessed_proficiency_level else None,
        verified_score=mine.verified_score if mine is not None else None,
        experience_months=ev.experience_months if ev is not None else None,
        experience_level=ev.experience_level.value if ev is not None and ev.experience_level else None,
        category=max(cats, key=cats.get),
        category_probs={k: round(v, 4) for k, v in cats.items()},
        contribution=round(contribution, 4),
    )


def load_assessments(db: "Session", profiles: list["Profile"]) -> dict:
    """Verifying assessments of the given profiles' skills, keyed by id (one query)."""
    from sqlalchemy import select

    from app.models.assessment import SkillAssessment

    ids = {ps.verified_assessment_id for p in profiles for ps in (p.skills or []) if ps.verified_assessment_id}
    if not ids:
        return {}
    return {a.id: a for a in db.scalars(select(SkillAssessment).where(SkillAssessment.id.in_(ids))).all()}

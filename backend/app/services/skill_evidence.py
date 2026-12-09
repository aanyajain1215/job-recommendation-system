"""Evidence about how well someone knows a skill — one place for every reader
(profile page, candidate ranking, employer talent view, roadmap).

Two kinds of evidence are kept apart and never merged into one number by hand:

* experience: months with the skill -> a level distribution from the learned
  experience prior (app.services.experience_prior). Shown as "From
  experience: <ordinal median>"; no months = "Experience not set".
* verification: the latest MCQ result (level + 0-100 IRT score), stored on
  the ProfileSkill row by app.services.assessment.

`posterior()` fuses both for ranking: experience prior x likelihood of every
answer the person gave for that skill (app.services.irt.fuse). Without fitted
IRT parameters the verified level is used as observed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.models.enums import ProficiencyLevel
from app.services import experience_prior

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models.skill import ProfileSkill

LEVELS = (ProficiencyLevel.BEGINNER, ProficiencyLevel.INTERMEDIATE, ProficiencyLevel.ADVANCED, ProficiencyLevel.EXPERT)
LEVEL_INDEX = {lvl: i for i, lvl in enumerate(LEVELS)}


def months_from_years(years: float | None) -> int | None:
    if years is None:
        return None
    return max(0, min(720, int(round(float(years) * 12))))


def experience_level(months: int | None) -> ProficiencyLevel | None:
    """Ordinal median of P(level | months); None = experience not set."""
    name = experience_prior.display_level(months)
    return ProficiencyLevel(name) if name else None


def set_experience(row: "ProfileSkill", months: int | None) -> None:
    """Write experience in months and keep the older columns in step
    (years_of_experience, and proficiency_level = the experience level)."""
    row.experience_months = months
    row.years_of_experience = None if months is None else round(months / 12.0, 2)
    row.proficiency_level = experience_level(months)


@dataclass
class SkillEvidence:
    experience_months: int | None
    experience_level: ProficiencyLevel | None
    verified_level: ProficiencyLevel | None
    verified_score: float | None
    level_probs: list[float] | None        # fused P(beginner..expert)
    p_at_least: list[float] | None         # P(level >= L)
    source: str                            # "fused" | "verified_only" | "experience_only" | "none"

    def p_meets(self, required: ProficiencyLevel | None) -> float | None:
        """P(level >= required) under the fused evidence."""
        if self.p_at_least is None:
            return None
        return self.p_at_least[LEVEL_INDEX[required or ProficiencyLevel.BEGINNER]]


def _responses(db: "Session", profile_id, skill_id):
    from sqlalchemy import select

    from app.models.assessment import SkillAssessment, SkillAssessmentItem
    from app.services.irt import Response

    rows = db.execute(
        select(SkillAssessmentItem.difficulty, SkillAssessmentItem.question_type,
               SkillAssessmentItem.chosen_index, SkillAssessmentItem.correct_index)
        .join(SkillAssessment, SkillAssessment.id == SkillAssessmentItem.assessment_id)
        .where(SkillAssessment.profile_id == profile_id, SkillAssessment.skill_id == skill_id,
               SkillAssessmentItem.chosen_index.is_not(None), SkillAssessmentItem.correct_index.is_not(None),
               SkillAssessmentItem.flagged.is_(False))
    ).all()
    return [Response(int(d), str(t), c == k) for d, t, c, k in rows if 1 <= int(d) <= 4]


def evidence(row: "ProfileSkill", db: "Session | None" = None, responses=None) -> SkillEvidence:
    """Experience and verification evidence for one profile skill."""
    from app.services import irt

    months = row.experience_months
    if months is None and row.years_of_experience is not None:
        months = months_from_years(row.years_of_experience)
    exp_lvl = experience_level(months)
    verified = row.assessed_proficiency_level
    prior = experience_prior.distribution(months)
    params = irt.load_params()
    if responses is None and db is not None and params is not None and verified is not None:
        responses = _responses(db, row.profile_id, row.skill_id)
    if params is not None and prior is not None and responses:
        fused = irt.fuse(prior, responses, params)
        return SkillEvidence(months, exp_lvl, verified, row.verified_score, fused.level_probs, fused.p_at_least, "fused")
    if verified is not None:
        # no fitted measurement model yet: the verified level is taken as observed
        probs = [0.0] * 4
        probs[LEVEL_INDEX[verified]] = 1.0
        return SkillEvidence(months, exp_lvl, verified, row.verified_score, probs, _tail(probs), "verified_only")
    if prior is not None and months is not None:
        return SkillEvidence(months, exp_lvl, None, None, prior, _tail(prior), "experience_only")
    return SkillEvidence(months, exp_lvl, None, None, None, None, "none")


def _tail(probs: list[float]) -> list[float]:
    return [round(sum(probs[k:]), 4) for k in range(len(probs))]

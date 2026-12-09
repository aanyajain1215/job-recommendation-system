"""Skill Gap endpoint (plan §18): GET /recommendations/{job_id}/gap."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user
from app.core.db import get_db
from app.models.job import Job
from app.models.profile import Profile
from app.models.skill import JobSkill, ProfileSkill
from app.models.user import User
from app.services.embeddings import ensure_job_embeddings
from app.services.experience import experience_gap, proficiency_gaps
from app.services.explanation import readiness_from_score
from app.services.gap_engine import compare
from app.services.recommender import _ProfileContext
from app.services.scoring import score_pair
from app.services.skill_graph import fetch_graph

router = APIRouter(prefix="/recommendations", tags=["gap"])


# ---------------------------------------------------------------------------
# Shared loaders (also used by api/roadmap.py — one code path)
# ---------------------------------------------------------------------------

def load_profile(db: Session, user_id: UUID) -> Profile:
    profile = db.scalar(
        select(Profile)
        .where(Profile.user_id == user_id)
        .options(
            selectinload(Profile.skills).selectinload(ProfileSkill.skill),
            selectinload(Profile.project_rows),
            selectinload(Profile.target_family),
        )
    )
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile


def load_job(db: Session, job_id: UUID) -> Job:
    job = db.scalar(
        select(Job)
        .where(Job.id == job_id)
        .options(
            selectinload(Job.skills).selectinload(JobSkill.skill),
            selectinload(Job.family),
            selectinload(Job.company),
        )
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------

class GapResponse(BaseModel):
    job_id: UUID
    job_title: str
    # Deterministic engine numbers (verbatim — the LLM never writes these)
    match_score: float
    gap_score: float
    readiness: dict[str, Any]
    classes: list[dict[str, Any]]
    counts: dict[str, int]
    missing_required: list[str]
    weakest_link: str | None
    reasons: list[str]
    # additive: proficiency vs the role's expected level (assessed > claimed),
    # and experience (de-overlapped professional + internship credit) vs seniority
    proficiency_gaps: list[dict[str, Any]] = []
    experience: dict[str, Any] | None = None
    # native jobs: the recruiter-model breakdown (verified / unverified /
    # missing skills); match_score is then 100 x P(shortlist), the number the
    # employer sees for this candidate
    suitability: dict[str, Any] | None = None
    # external (Adzuna) jobs: the criteria-fit x preference score the feed uses
    external_ranking: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@router.get("/{job_id}/gap", response_model=GapResponse)
def get_job_gap(
    job_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> GapResponse:
    """Four-class skill gap for one job (plan §8), plus — for jobs posted
    on the platform — the shortlist score from the recruiter model, so the
    match shown here equals the feed card and the employer's talent list.
    """
    profile = load_profile(db, current_user.id)
    job = load_job(db, job_id)

    ensure_job_embeddings([job])
    ctx = _ProfileContext(profile)
    inputs = ctx.inputs_for(job)
    gap = compare(inputs, graph=fetch_graph(db))

    final = score_pair(inputs).final
    suitability = None
    external_ranking = None
    if (getattr(job, "source", None) or "native") != "native":
        from app.services.ranking import external

        if external.available():
            e = external.rank_external(db, profile, [external.posting_from_job(job)])[0]
            final = e.match
            external_ranking = e.as_dict()
    else:
        from app.services import job_level
        from app.services.ranking import native

        level_probs = None
        if any(js.required_proficiency is None for js in (job.skills or [])):
            level_probs = job_level.predict_one(job.title, job.description or "")
        s = native.suitability(db, profile, job, job_level_probs=level_probs,
                               assessments=native.load_assessments(db, [profile]))
        if s is not None:
            final = s.score
            suitability = s.as_dict()

    return GapResponse(
        job_id=job.id,
        job_title=job.title,
        match_score=round(final, 2),
        gap_score=round(gap.gap_score, 2),
        readiness=readiness_from_score(final),
        classes=gap.classes,
        counts=gap.counts,
        missing_required=gap.missing_required,
        weakest_link=gap.weakest_link,
        reasons=gap.reasons,
        proficiency_gaps=proficiency_gaps(profile, [r.name for r in inputs.job_skills], job.experience_level),
        experience=experience_gap(profile, job.experience_level),
        suitability=suitability,
        external_ranking=external_ranking,
    )

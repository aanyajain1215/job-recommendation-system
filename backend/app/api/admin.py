"""Admin operations API (plan §21/§22, §18 admin surface).

Every route is gated behind ``require_roles(ADMIN)``:

- ``GET  /admin/skills``                 — skill inventory with usage counts
- ``POST /admin/skills/merge``           — transactional merge (demo §24.8)
- ``GET  /admin/jobs/duplicates``        — embedding cos ≥ .92 + title similarity
- ``GET  /admin/llm-usage``              — cost meter + per-route rollup (§22)
- ``GET  /admin/parse-failures``         — failed/stuck resume parses
- ``POST /admin/parse-failures/{id}/retry``
- ``GET  /admin/config``                 — scoring weights + LLM kill-switch state
- ``PUT  /admin/config``                 — weights validated Σ=1 on save (§7)
- ``GET  /admin/models``                 — trained-artifact registry (§6)

Data-integrity rules (§22): the merge runs in a single transaction;
``recommendations``/``skill_gaps`` JSONB snapshots are immutable audit rows
and are never rewritten.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import require_roles
from app.api.profiles import UPLOAD_DIR, _run_resume_parse
from app.core.config import get_settings
from app.core.db import get_db
from app.models.application import Application
from app.models.career_path import CareerPathStep, LearningResource
from app.models.company import Company
from app.models.enums import (
    ApplicationStatus,
    FlagSeverity,
    FlagStatus,
    FlagTargetType,
    JobStatus,
    UserRole,
)
from app.models.feedback import SkillAffinity
from app.models.job import Job
from app.models.moderation import ModerationFlag
from app.models.ops import LlmUsage, ModelRegistry
from app.models.profile import Profile
from app.models.profile_entities import Resume
from app.models.skill import JobSkill, ProfileSkill, Skill
from app.models.skill_graph import SkillAlias, SkillEdge
from app.models.user import User
from app.services import runtime_config

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

AdminDep = Annotated[User, Depends(require_roles(UserRole.ADMIN))]
DbDep = Annotated[Session, Depends(get_db)]

# Rough $/1M-token list prices for the admin cost meter (§22) — estimates only.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-1.5-flash": (0.075, 0.30),
}

DUPLICATE_COS_THRESHOLD = 0.92
DUPLICATE_TITLE_MIN = 0.60
STUCK_PARSE_MINUTES = 15


class SkillMergeRequest(BaseModel):
    source_id: UUID = Field(description="Skill to absorb and remove")
    target_id: UUID = Field(description="Canonical skill that survives")


class ConfigUpdateRequest(BaseModel):
    weights: dict[str, float]


class UserUpdateRequest(BaseModel):
    is_active: bool | None = None
    role: UserRole | None = None


class JobStatusUpdateRequest(BaseModel):
    status: JobStatus


# ---------------------------------------------------------------------------
# Overview + user/job administration (everything below is read live from DB)
# ---------------------------------------------------------------------------


@router.get("/overview")
def overview(_: AdminDep, db: DbDep) -> dict[str, Any]:
    """Single DB-backed snapshot for the admin landing page."""
    now = datetime.now(timezone.utc)
    week_ago = now - timedelta(days=7)
    month_ago = now - timedelta(days=30)
    day_ago = now - timedelta(hours=24)
    online_window = now - timedelta(minutes=5)
    stuck_before = now - timedelta(minutes=STUCK_PARSE_MINUTES)

    def count(stmt) -> int:
        return int(db.scalar(stmt) or 0)

    role_counts = {
        role.value: int(total)
        for role, total in db.execute(
            select(User.role, func.count(User.id)).group_by(User.role)
        ).all()
    }
    job_status_counts = {
        value.value: int(total)
        for value, total in db.execute(
            select(Job.status, func.count(Job.id)).group_by(Job.status)
        ).all()
    }
    application_status_counts = {
        value.value: int(total)
        for value, total in db.execute(
            select(Application.status, func.count(Application.id)).group_by(
                Application.status
            )
        ).all()
    }
    llm_totals = db.execute(
        select(
            func.count(LlmUsage.id),
            func.coalesce(func.sum(LlmUsage.prompt_tokens), 0),
            func.coalesce(func.sum(LlmUsage.completion_tokens), 0),
            func.coalesce(
                func.sum(case((LlmUsage.flagged == True, 1), else_=0)), 0  # noqa: E712
            ),
            func.coalesce(
                func.sum(case((LlmUsage.created_at >= week_ago, 1), else_=0)), 0
            ),
        )
    ).one()

    # ---- live usage (last_active_at is refreshed on authenticated requests) ----
    online_now = count(
        select(func.count(User.id)).where(User.last_active_at >= online_window)
    )
    active_today = count(
        select(func.count(User.id)).where(User.last_active_at >= day_ago)
    )
    active_week = count(
        select(func.count(User.id)).where(User.last_active_at >= week_ago)
    )
    active_month = count(
        select(func.count(User.id)).where(User.last_active_at >= month_ago)
    )

    # ---- hiring outcomes ----
    hires = count(
        select(func.count(Application.id)).where(
            Application.status == ApplicationStatus.HIRED
        )
    )
    offers = count(
        select(func.count(Application.id)).where(
            Application.status == ApplicationStatus.OFFER
        )
    )
    job_seekers_hired = count(
        select(func.count(func.distinct(Application.user_id))).where(
            Application.status == ApplicationStatus.HIRED
        )
    )
    hires_last_30d = count(
        select(func.count(Application.id)).where(
            Application.status == ApplicationStatus.HIRED,
            Application.updated_at >= month_ago,
        )
    )
    applicants = count(
        select(func.count(func.distinct(Application.user_id))).where(
            Application.status != ApplicationStatus.SAVED
        )
    )
    employers_with_hires = count(
        select(func.count(func.distinct(Job.company_id)))
        .join(Application, Application.job_id == Job.id)
        .where(Application.status == ApplicationStatus.HIRED)
    )

    # ---- employer health ----
    companies_total = count(select(func.count(Company.id)))
    companies_verified = count(
        select(func.count(Company.id)).where(Company.is_verified == True)  # noqa: E712
    )
    companies_active_owners = count(
        select(func.count(func.distinct(Company.created_by_user_id)))
        .join(User, User.id == Company.created_by_user_id)
        .where(User.is_active == True)  # noqa: E712
    )
    companies_with_published_jobs = count(
        select(func.count(func.distinct(Job.company_id))).where(
            Job.status == JobStatus.PUBLISHED
        )
    )

    # ---- trust & safety ----
    open_flags = count(
        select(func.count(ModerationFlag.id)).where(
            ModerationFlag.status == FlagStatus.OPEN
        )
    )
    high_severity_flags = count(
        select(func.count(ModerationFlag.id)).where(
            ModerationFlag.status == FlagStatus.OPEN,
            ModerationFlag.severity == FlagSeverity.HIGH,
        )
    )
    flagged_jobs = count(
        select(func.count(func.distinct(ModerationFlag.target_id))).where(
            ModerationFlag.status == FlagStatus.OPEN,
            ModerationFlag.target_type == FlagTargetType.JOB,
        )
    )
    flagged_companies = count(
        select(func.count(func.distinct(ModerationFlag.target_id))).where(
            ModerationFlag.status == FlagStatus.OPEN,
            ModerationFlag.target_type == FlagTargetType.COMPANY,
        )
    )
    # User reports: listings reported by >= MULTI_REPORT_THRESHOLD distinct people
    from app.services.job_reports import MULTI_REPORT_THRESHOLD, USER_REPORT

    reporters_per_job = (
        select(
            ModerationFlag.target_id,
            func.count(func.distinct(ModerationFlag.created_by_user_id)).label("n"),
        )
        .where(
            ModerationFlag.status == FlagStatus.OPEN,
            ModerationFlag.target_type == FlagTargetType.JOB,
            ModerationFlag.origin == USER_REPORT,
        )
        .group_by(ModerationFlag.target_id)
        .subquery()
    )
    user_reported_jobs = count(select(func.count()).select_from(reporters_per_job))
    multi_reported_jobs = count(
        select(func.count()).select_from(reporters_per_job).where(reporters_per_job.c.n >= MULTI_REPORT_THRESHOLD)
    )
    removed_jobs = count(select(func.count(Job.id)).where(Job.moderation_removed_at.is_not(None)))
    flagged_users = count(
        select(func.count(func.distinct(ModerationFlag.target_id))).where(
            ModerationFlag.status == FlagStatus.OPEN,
            ModerationFlag.target_type == FlagTargetType.USER,
        )
    )
    resolved_last_7d = count(
        select(func.count(ModerationFlag.id)).where(
            ModerationFlag.status.in_([FlagStatus.RESOLVED, FlagStatus.DISMISSED]),
            ModerationFlag.resolved_at >= week_ago,
        )
    )

    return {
        "generated_at": now.isoformat(),
        "users": {
            "total": count(select(func.count(User.id))),
            "active": count(select(func.count(User.id)).where(User.is_active == True)),  # noqa: E712
            "job_seekers": role_counts.get(UserRole.JOB_SEEKER.value, 0),
            "employers": role_counts.get(UserRole.EMPLOYER.value, 0),
            "admins": role_counts.get(UserRole.ADMIN.value, 0),
            "new_last_7d": count(
                select(func.count(User.id)).where(User.created_at >= week_ago)
            ),
            "deactivated": count(
                select(func.count(User.id)).where(User.is_active == False)  # noqa: E712
            ),
            # Live usage — refreshed on authenticated requests (5-minute window).
            "online_now": online_now,
            "active_today": active_today,
            "active_week": active_week,
            "active_month": active_month,
        },
        "profiles": {
            "total": count(select(func.count(Profile.id))),
            "with_resume": count(
                select(func.count(Profile.id)).where(Profile.resume_url.isnot(None))
            ),
        },
        "companies": {
            "total": companies_total,
            "verified": companies_verified,
            "unverified": max(0, companies_total - companies_verified),
            "active_owners": companies_active_owners,
            "with_published_jobs": companies_with_published_jobs,
            "new_last_7d": count(
                select(func.count(Company.id)).where(Company.created_at >= week_ago)
            ),
        },
        "jobs": {
            "total": count(select(func.count(Job.id))),
            "published": job_status_counts.get(JobStatus.PUBLISHED.value, 0),
            "draft": job_status_counts.get(JobStatus.DRAFT.value, 0),
            "closed": job_status_counts.get(JobStatus.CLOSED.value, 0),
            "archived": job_status_counts.get(JobStatus.ARCHIVED.value, 0),
            "new_last_7d": count(
                select(func.count(Job.id)).where(Job.created_at >= week_ago)
            ),
        },
        "applications": {
            "total": count(select(func.count(Application.id))),
            "last_7d": count(
                select(func.count(Application.id)).where(
                    Application.applied_at >= week_ago
                )
            ),
            "by_status": application_status_counts,
            # ---- hiring outcomes (the platform's actual success metric) ----
            "hires": hires,
            "job_seekers_hired": job_seekers_hired,
            "offers": offers,
            "hires_last_30d": hires_last_30d,
            "applicants": applicants,
            "employers_with_hires": employers_with_hires,
            "hire_rate": (
                round(100.0 * job_seekers_hired / applicants, 1)
                if applicants
                else 0.0
            ),
        },
        "moderation": {
            "open_flags": open_flags,
            "high_severity_flags": high_severity_flags,
            "flagged_jobs": flagged_jobs,
            "flagged_companies": flagged_companies,
            "flagged_users": flagged_users,
            "resolved_last_7d": resolved_last_7d,
            "user_reported_jobs": user_reported_jobs,
            "multi_reported_jobs": multi_reported_jobs,
            "multi_report_threshold": MULTI_REPORT_THRESHOLD,
            "removed_jobs": removed_jobs,
        },
        "skills": {
            "total": count(select(func.count(Skill.id))),
            "embedded": count(
                select(func.count(Skill.id)).where(Skill.embedding.isnot(None))
            ),
        },
        "llm": {
            "calls": int(llm_totals[0] or 0),
            "prompt_tokens": int(llm_totals[1] or 0),
            "completion_tokens": int(llm_totals[2] or 0),
            "flagged": int(llm_totals[3] or 0),
            "last_7d": int(llm_totals[4] or 0),
        },
        "parse_failures": {
            "failed": count(
                select(func.count(Resume.id)).where(Resume.parse_status == "failed")
            ),
            "stuck": count(
                select(func.count(Resume.id)).where(
                    Resume.parse_status == "parsing",
                    Resume.created_at < stuck_before,
                )
            ),
        },
    }


@router.get("/users")
def list_users(
    _: AdminDep,
    db: DbDep,
    q: Annotated[str | None, Query(max_length=200)] = None,
    role: Annotated[UserRole | None, Query()] = None,
    is_active: Annotated[bool | None, Query()] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict[str, Any]:
    """Paginated account directory with profile, company and application counts."""
    conditions = []
    if q:
        conditions.append(User.email.ilike(f"%{q.strip()}%"))
    if role is not None:
        conditions.append(User.role == role)
    if is_active is not None:
        conditions.append(User.is_active == is_active)

    total = int(db.scalar(select(func.count(User.id)).where(*conditions)) or 0)
    rows = db.scalars(
        select(User)
        .options(selectinload(User.profile))
        .where(*conditions)
        .order_by(User.created_at.desc(), User.id)
        .offset((page - 1) * limit)
        .limit(limit)
    ).all()

    user_ids = [u.id for u in rows]
    app_counts: dict[UUID, int] = {}
    company_counts: dict[UUID, int] = {}
    hire_counts: dict[UUID, int] = {}
    open_flags: dict[UUID, int] = {}
    if user_ids:
        app_counts = dict(
            db.execute(
                select(Application.user_id, func.count(Application.id))
                .where(Application.user_id.in_(user_ids))
                .group_by(Application.user_id)
            ).all()
        )
        hire_counts = dict(
            db.execute(
                select(Application.user_id, func.count(Application.id))
                .where(
                    Application.user_id.in_(user_ids),
                    Application.status == ApplicationStatus.HIRED,
                )
                .group_by(Application.user_id)
            ).all()
        )
        company_counts = dict(
            db.execute(
                select(Company.created_by_user_id, func.count(Company.id))
                .where(Company.created_by_user_id.in_(user_ids))
                .group_by(Company.created_by_user_id)
            ).all()
        )

        # Open flags raised directly against the account, its companies or its
        # postings — one number the admin can sort on.
        for target_type in (
            FlagTargetType.USER,
            FlagTargetType.COMPANY,
            FlagTargetType.JOB,
        ):
            if target_type == FlagTargetType.USER:
                owner_map = {uid: uid for uid in user_ids}
            elif target_type == FlagTargetType.COMPANY:
                owner_map = dict(
                    db.execute(
                        select(Company.id, Company.created_by_user_id).where(
                            Company.created_by_user_id.in_(user_ids)
                        )
                    ).all()
                )
            else:
                owner_map = dict(
                    db.execute(
                        select(Job.id, Job.posted_by_user_id).where(
                            Job.posted_by_user_id.in_(user_ids)
                        )
                    ).all()
                )
            if not owner_map:
                continue
            rows_flagged = db.execute(
                select(ModerationFlag.target_id, func.count(ModerationFlag.id))
                .where(
                    ModerationFlag.status == FlagStatus.OPEN,
                    ModerationFlag.target_type == target_type,
                    ModerationFlag.target_id.in_(list(owner_map.keys())),
                )
                .group_by(ModerationFlag.target_id)
            ).all()
            for target_id, count in rows_flagged:
                owner_id = owner_map.get(target_id)
                if owner_id is not None:
                    open_flags[owner_id] = open_flags.get(owner_id, 0) + int(count)

    return {
        "items": [
            {
                "id": str(user.id),
                "email": user.email,
                "role": user.role.value,
                "is_active": user.is_active,
                "is_verified": user.is_verified,
                "created_at": (
                    user.created_at.isoformat() if user.created_at else None
                ),
                "last_active_at": (
                    user.last_active_at.isoformat() if user.last_active_at else None
                ),
                "profile": (
                    {
                        "first_name": user.profile.first_name,
                        "last_name": user.profile.last_name,
                        "headline": user.profile.headline,
                        "location": user.profile.location,
                        "years_of_experience": user.profile.years_of_experience,
                    }
                    if user.profile is not None
                    else None
                ),
                "companies": int(company_counts.get(user.id, 0)),
                "applications": int(app_counts.get(user.id, 0)),
                "hired": int(hire_counts.get(user.id, 0)),
                "open_flags": int(open_flags.get(user.id, 0)),
            }
            for user in rows
        ],
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": max(1, math.ceil(total / limit)),
    }


@router.patch("/users/{user_id}")
def update_user(
    user_id: UUID,
    payload: UserUpdateRequest,
    admin: AdminDep,
    db: DbDep,
) -> dict[str, Any]:
    """Activate/deactivate an account or change its role.

    An admin cannot lock themselves out of the console or demote their own
    account — that keeps at least one operator able to reach this page.
    """
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found."
        )

    if user.id == admin.id and (
        payload.is_active is False
        or (payload.role is not None and payload.role != UserRole.ADMIN)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot deactivate or demote your own admin account.",
        )

    if payload.is_active is not None:
        user.is_active = payload.is_active
    if payload.role is not None:
        user.role = payload.role
    db.commit()

    return {
        "status": "updated",
        "user": {
            "id": str(user.id),
            "role": user.role.value,
            "is_active": user.is_active,
        },
    }


@router.get("/jobs")
def list_jobs(
    _: AdminDep,
    db: DbDep,
    q: Annotated[str | None, Query(max_length=200)] = None,
    job_status: Annotated[JobStatus | None, Query(alias="status")] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict[str, Any]:
    """Paginated moderation queue of native postings (live API jobs are transient)."""
    conditions = []
    if q:
        conditions.append(Job.title.ilike(f"%{q.strip()}%"))
    if job_status is not None:
        conditions.append(Job.status == job_status)

    total = int(db.scalar(select(func.count(Job.id)).where(*conditions)) or 0)
    rows = db.execute(
        select(Job, Company.name)
        .join(Company, Company.id == Job.company_id)
        .where(*conditions)
        .order_by(Job.created_at.desc(), Job.id)
        .offset((page - 1) * limit)
        .limit(limit)
    ).all()

    job_ids = [job.id for job, _company_name in rows]
    applicant_counts: dict[UUID, int] = {}
    if job_ids:
        applicant_counts = dict(
            db.execute(
                select(Application.job_id, func.count(Application.id))
                .where(Application.job_id.in_(job_ids))
                .group_by(Application.job_id)
            ).all()
        )

    return {
        "items": [
            {
                "id": str(job.id),
                "title": job.title,
                "company_name": company_name,
                "location": job.location,
                "is_remote": job.is_remote,
                "employment_type": job.employment_type.value,
                "experience_level": job.experience_level.value,
                "status": job.status.value,
                "source": job.source,
                "applicants": int(applicant_counts.get(job.id, 0)),
                "created_at": job.created_at.isoformat() if job.created_at else None,
            }
            for job, company_name in rows
        ],
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": max(1, math.ceil(total / limit)),
    }


@router.patch("/jobs/{job_id}")
def update_job_status(
    job_id: UUID,
    payload: JobStatusUpdateRequest,
    admin: AdminDep,
    db: DbDep,
) -> dict[str, Any]:
    """Moderate a posting by moving it between draft/published/closed/archived.

    Taking a posting down locks it (the employer cannot republish);
    publishing it again lifts the lock."""
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job posting not found."
        )
    from app.services.job_reports import lock_on_admin_status_change

    lock_on_admin_status_change(job, admin, payload.status)
    job.status = payload.status
    job.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {
        "status": "updated",
        "job": {"id": str(job.id), "status": job.status.value},
    }


# ---------------------------------------------------------------------------
# Skills inventory + transactional merge
# ---------------------------------------------------------------------------


@router.get("/skills")
def list_skills(
    _: AdminDep,
    db: DbDep,
    q: Annotated[str | None, Query(max_length=100)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """Skill inventory with live usage counts — the merge picker's data."""
    profiles_cnt = (
        select(ProfileSkill.profile_id, ProfileSkill.skill_id)
        .where(ProfileSkill.skill_id == Skill.id)
        .subquery()
    )
    jobs_cnt = (
        select(JobSkill.job_id, JobSkill.skill_id)
        .where(JobSkill.skill_id == Skill.id)
        .subquery()
    )
    aliases_cnt = (
        select(SkillAlias.id, SkillAlias.skill_id)
        .where(SkillAlias.skill_id == Skill.id)
        .subquery()
    )

    stmt = (
        select(
            Skill,
            func.count(func.distinct(profiles_cnt.c.profile_id)),
            func.count(func.distinct(jobs_cnt.c.job_id)),
            func.count(func.distinct(aliases_cnt.c.id)),
        )
        .select_from(Skill)
        .outerjoin(profiles_cnt, profiles_cnt.c.skill_id == Skill.id)
        .outerjoin(jobs_cnt, jobs_cnt.c.skill_id == Skill.id)
        .outerjoin(aliases_cnt, aliases_cnt.c.skill_id == Skill.id)
        .group_by(Skill.id)
        .order_by(
            (
                func.count(func.distinct(profiles_cnt.c.profile_id))
                + func.count(func.distinct(jobs_cnt.c.job_id))
            ).desc(),
            Skill.name,
        )
        .limit(limit)
    )
    if q:
        stmt = stmt.where(Skill.name.ilike(f"%{q.strip()}%"))

    rows = db.execute(stmt).all()
    total = db.scalar(select(func.count(Skill.id))) or 0
    return {
        "total_skills": int(total),
        "items": [
            {
                "id": str(skill.id),
                "name": skill.name,
                "category": skill.category,
                "profiles": int(profile_count),
                "jobs": int(job_count),
                "aliases": int(alias_count),
                "has_embedding": skill.embedding is not None,
            }
            for skill, profile_count, job_count, alias_count in rows
        ],
    }


def _merge_profile_skills(db: Session, source_id: UUID, target_id: UUID) -> dict[str, int]:
    existing = set(
        db.scalars(
            select(ProfileSkill.profile_id).where(ProfileSkill.skill_id == target_id)
        ).all()
    )
    moved = deduped = 0
    for row in db.scalars(
        select(ProfileSkill).where(ProfileSkill.skill_id == source_id)
    ).all():
        if row.profile_id in existing:
            db.delete(row)
            deduped += 1
        else:
            row.skill_id = target_id
            moved += 1
    return {"moved": moved, "deduped": deduped}


def _merge_job_skills(db: Session, source_id: UUID, target_id: UUID) -> dict[str, int]:
    existing = set(
        db.scalars(
            select(JobSkill.job_id).where(JobSkill.skill_id == target_id)
        ).all()
    )
    moved = deduped = 0
    for row in db.scalars(
        select(JobSkill).where(JobSkill.skill_id == source_id)
    ).all():
        if row.job_id in existing:
            db.delete(row)
            deduped += 1
        else:
            row.skill_id = target_id
            moved += 1
    return {"moved": moved, "deduped": deduped}


def _merge_aliases(db: Session, source: Skill, target: Skill) -> dict[str, int]:
    """Aliases are globally unique — colliding rows are dropped, rest re-pointed."""
    taken = {
        (a.alias or "").strip().lower()
        for a in db.scalars(select(SkillAlias)).all()
        if a.skill_id != source.id
    }
    moved = dropped = 0
    for alias in db.scalars(
        select(SkillAlias).where(SkillAlias.skill_id == source.id)
    ).all():
        key = (alias.alias or "").strip().lower()
        if key in taken:
            db.delete(alias)
            dropped += 1
        else:
            alias.skill_id = target.id
            taken.add(key)
            moved += 1

    # Preserve the absorbed name as an alias so old resumes/jobs still resolve.
    source_key = source.name.strip().lower()
    if source_key not in taken:
        db.add(
            SkillAlias(
                alias=source.name,
                skill_id=target.id,
                confidence=1.0,
                source="admin",
            )
        )
        moved += 1
    return {"moved": moved, "dropped": dropped}


def _merge_edges(db: Session, source_id: UUID, target_id: UUID) -> dict[str, int]:
    """Rebuild source edges onto the target, skipping duplicates/self-loops."""
    src_edges = db.scalars(
        select(SkillEdge).where(
            (SkillEdge.from_skill_id == source_id)
            | (SkillEdge.to_skill_id == source_id)
        )
    ).all()
    if not src_edges:
        return {"moved": 0, "skipped": 0}

    payload = [
        (
            target_id if e.from_skill_id == source_id else e.from_skill_id,
            target_id if e.to_skill_id == source_id else e.to_skill_id,
            e.edge_type,
            e.weight,
            e.source,
            e.approved,
        )
        for e in src_edges
    ]
    for edge in src_edges:
        db.delete(edge)
    db.flush()

    existing = set(
        db.execute(
            select(SkillEdge.from_skill_id, SkillEdge.to_skill_id, SkillEdge.edge_type)
        ).all()
    )

    moved = skipped = 0
    for frm, to, edge_type, weight, edge_source, approved in payload:
        if frm == to or (frm, to, edge_type) in existing:
            skipped += 1
            continue
        db.add(
            SkillEdge(
                from_skill_id=frm,
                to_skill_id=to,
                edge_type=edge_type,
                weight=weight,
                source=edge_source,
                approved=approved,
            )
        )
        existing.add((frm, to, edge_type))
        moved += 1
    return {"moved": moved, "skipped": skipped}


def _merge_affinities(db: Session, source_id: UUID, target_id: UUID) -> dict[str, int]:
    existing = set(
        db.scalars(
            select(SkillAffinity.profile_id).where(SkillAffinity.skill_id == target_id)
        ).all()
    )
    moved = deduped = 0
    for row in db.scalars(
        select(SkillAffinity).where(SkillAffinity.skill_id == source_id)
    ).all():
        if row.profile_id in existing:
            db.delete(row)
            deduped += 1
        else:
            row.skill_id = target_id
            moved += 1
    return {"moved": moved, "deduped": deduped}


@router.post("/skills/merge")
def merge_skills(
    payload: SkillMergeRequest,
    _: AdminDep,
    db: DbDep,
) -> dict[str, Any]:
    """Plan §24.8 demo: merge `Node`/`NodeJS` — every profile, job, alias,
    edge, affinity and learning resource is re-pointed in ONE transaction,
    then the target embedding is refreshed.  JSONB audit snapshots stay
    immutable (§22)."""
    if payload.source_id == payload.target_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Source and target must be different skills.",
        )
    source = db.get(Skill, payload.source_id)
    target = db.get(Skill, payload.target_id)
    if source is None or target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Both source and target skills must exist.",
        )

    report: dict[str, Any] = {
        "source": {"id": str(source.id), "name": source.name},
        "target": {"id": str(target.id), "name": target.name},
    }

    try:
        report["profile_skills"] = _merge_profile_skills(db, source.id, target.id)
        report["job_skills"] = _merge_job_skills(db, source.id, target.id)
        report["skill_aliases"] = _merge_aliases(db, source, target)
        report["skill_edges"] = _merge_edges(db, source.id, target.id)
        report["skill_affinities"] = _merge_affinities(db, source.id, target.id)

        # Learning resources (CASCADE would drop them) + path steps (SET NULL).
        for model in (LearningResource, CareerPathStep):
            for row in db.scalars(
                select(model).where(model.skill_id == source.id)
            ).all():
                row.skill_id = target.id
            report[model.__tablename__] = "re-pointed"

        # Flush all pending re-points FIRST: with autoflush=False a single
        # flush would order the skills DELETE before the profile_skills /
        # job_skills UPDATEs (FK dependency), and SQL ON DELETE CASCADE
        # would wipe rows we just re-pointed to the target.
        db.flush()
        # Absorbed skill row — ORM cascades clean up any leftover links.
        db.delete(source)
        db.flush()

        # Refresh the surviving embedding (demo §24.8: "embeddings refreshed").
        embedding_refreshed = False
        try:
            from app.services.embeddings import get_embedder

            target.embedding = get_embedder().encode_one(target.name)
            embedding_refreshed = True
        except Exception:  # pragma: no cover - embedder optional at ops time
            log.exception("Embedding refresh failed for skill %s", target.id)
        report["embedding_refreshed"] = embedding_refreshed

        db.commit()
    except Exception:
        db.rollback()
        log.exception("Skill merge failed; transaction rolled back")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Merge failed and was rolled back — no partial changes.",
        )

    return {"status": "merged", **report}


# ---------------------------------------------------------------------------
# Duplicate job detection (detection ships; auto-merge is a cut line §24)
# ---------------------------------------------------------------------------


@router.get("/jobs/duplicates")
def job_duplicates(
    _: AdminDep,
    db: DbDep,
    threshold: Annotated[float, Query(ge=0.5, le=1.0)] = DUPLICATE_COS_THRESHOLD,
    title_min: Annotated[float, Query(ge=0.0, le=1.0)] = DUPLICATE_TITLE_MIN,
) -> dict[str, Any]:
    """Candidate duplicate postings: embedding cosine ≥ threshold AND title
    similarity ≥ title_min.  Read-only — merging is a human decision (§24)."""
    rows = db.execute(
        select(Job.id, Job.title, Job.location, Job.created_at, Job.embedding)
        .where(Job.embedding.isnot(None))
        .order_by(Job.created_at)
    ).all()

    vectors: list[tuple[Any, list[float]]] = []
    for job in rows:
        try:
            vec = [float(x) for x in (job.embedding or [])]
        except TypeError:  # numpy array from pgvector
            vec = [float(x) for x in list(job.embedding or [])]
        if vec:
            vectors.append((job, vec))

    norms = [
        math.sqrt(sum(v * v for v in vec)) or 1.0 for _, vec in vectors
    ]
    skill_counts = dict(
        db.execute(
            select(JobSkill.job_id, func.count()).group_by(JobSkill.job_id)
        ).all()
    )

    pairs: list[dict[str, Any]] = []
    for i in range(len(vectors)):
        job_a, vec_a = vectors[i]
        title_a = (job_a.title or "").strip().lower()
        for j in range(i + 1, len(vectors)):
            job_b, vec_b = vectors[j]
            cos = sum(x * y for x, y in zip(vec_a, vec_b)) / (
                norms[i] * norms[j]
            )
            if cos < threshold:
                continue
            title_b = (job_b.title or "").strip().lower()
            title_sim = SequenceMatcher(None, title_a, title_b).ratio()
            if title_sim < title_min:
                continue

            # Survivor: more linked skills, then the older posting, then id.
            count_a = skill_counts.get(job_a.id, 0)
            count_b = skill_counts.get(job_b.id, 0)
            if count_a != count_b:
                survivor, retired = job_a, job_b
            else:
                survivor, retired = (
                    (job_a, job_b)
                    if (job_a.created_at, str(job_a.id))
                    <= (job_b.created_at, str(job_b.id))
                    else (job_b, job_a)
                )
            pairs.append(
                {
                    "cosine": round(cos, 4),
                    "title_similarity": round(title_sim, 4),
                    "job_a": {
                        "id": str(job_a.id),
                        "title": job_a.title,
                        "location": job_a.location,
                        "skills": count_a,
                    },
                    "job_b": {
                        "id": str(job_b.id),
                        "title": job_b.title,
                        "location": job_b.location,
                        "skills": count_b,
                    },
                    "suggested_survivor_id": str(survivor.id),
                    "suggested_retire_id": str(retired.id),
                }
            )

    pairs.sort(key=lambda p: -p["cosine"])
    return {
        "threshold": threshold,
        "title_similarity_min": title_min,
        "jobs_examined": len(vectors),
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# LLM usage cost meter (§22)
# ---------------------------------------------------------------------------


@router.get("/llm-usage")
def llm_usage(_: AdminDep, db: DbDep) -> dict[str, Any]:
    totals = db.execute(
        select(
            func.count(LlmUsage.id),
            func.coalesce(func.sum(LlmUsage.prompt_tokens), 0),
            func.coalesce(func.sum(LlmUsage.completion_tokens), 0),
            func.coalesce(
                func.sum(case((LlmUsage.cached == True, 1), else_=0)), 0  # noqa: E712
            ),
            func.coalesce(
                func.sum(case((LlmUsage.flagged == True, 1), else_=0)), 0  # noqa: E712
            ),
            func.avg(LlmUsage.latency_ms),
        )
    ).one()

    by_route = db.execute(
        select(
            LlmUsage.route,
            func.count(LlmUsage.id),
            func.coalesce(func.sum(LlmUsage.prompt_tokens), 0),
            func.coalesce(func.sum(LlmUsage.completion_tokens), 0),
            func.avg(LlmUsage.latency_ms),
            func.coalesce(
                func.sum(case((LlmUsage.flagged == True, 1), else_=0)), 0  # noqa: E712
            ),
        )
        .group_by(LlmUsage.route)
        .order_by(func.count(LlmUsage.id).desc())
    ).all()

    by_model = db.execute(
        select(
            LlmUsage.provider,
            LlmUsage.model,
            func.count(LlmUsage.id),
            func.coalesce(func.sum(LlmUsage.prompt_tokens), 0),
            func.coalesce(func.sum(LlmUsage.completion_tokens), 0),
        )
        .group_by(LlmUsage.provider, LlmUsage.model)
        .order_by(func.count(LlmUsage.id).desc())
    ).all()

    # Rough cost estimate (§22 cost meter) — unknown models report null.
    estimated_cost = 0.0
    cost_known = True
    for _provider, model, _count, prompt_tokens, completion_tokens in by_model:
        pricing = MODEL_PRICING.get(model)
        if pricing is None:
            cost_known = False
            continue
        in_price, out_price = pricing
        estimated_cost += (
            float(prompt_tokens) * in_price + float(completion_tokens) * out_price
        ) / 1_000_000

    recent = db.scalars(
        select(LlmUsage).order_by(LlmUsage.created_at.desc()).limit(25)
    ).all()

    settings = get_settings()
    return {
        "totals": {
            "calls": int(totals[0] or 0),
            "prompt_tokens": int(totals[1] or 0),
            "completion_tokens": int(totals[2] or 0),
            "cache_hits": int(totals[3] or 0),
            "flagged": int(totals[4] or 0),
            "avg_latency_ms": round(float(totals[5] or 0), 1),
            "estimated_cost_usd": round(estimated_cost, 6) if cost_known else None,
        },
        "by_route": [
            {
                "route": route,
                "calls": int(count),
                "prompt_tokens": int(pt),
                "completion_tokens": int(ct),
                "avg_latency_ms": round(float(avg or 0), 1),
                "flagged": int(flagged),
            }
            for route, count, pt, ct, avg, flagged in by_route
        ],
        "by_model": [
            {
                "provider": provider,
                "model": model,
                "calls": int(count),
                "prompt_tokens": int(pt),
                "completion_tokens": int(ct),
                "estimated_cost_usd": (
                    round(
                        (float(pt) * MODEL_PRICING[model][0]
                         + float(ct) * MODEL_PRICING[model][1])
                        / 1_000_000,
                        6,
                    )
                    if model in MODEL_PRICING
                    else None
                ),
            }
            for provider, model, count, pt, ct in by_model
        ],
        "recent": [
            {
                "id": str(row.id),
                "route": row.route,
                "provider": row.provider,
                "model": row.model,
                "prompt_tokens": row.prompt_tokens,
                "completion_tokens": row.completion_tokens,
                "latency_ms": row.latency_ms,
                "cached": row.cached,
                "flagged": row.flagged,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in recent
        ],
        "llm_enabled": settings.llm_enabled,
    }


# ---------------------------------------------------------------------------
# Parse failures + retry
# ---------------------------------------------------------------------------


@router.get("/parse-failures")
def parse_failures(_: AdminDep, db: DbDep) -> dict[str, Any]:
    """Failed resume parses, plus rows stuck in 'parsing' beyond the SLA."""
    rows = db.scalars(
        select(Resume).where(Resume.parse_status.in_(["failed", "parsing"]))
    ).all()

    items: list[dict[str, Any]] = []
    for row in rows:
        stuck = False
        if row.parse_status == "parsing" and row.created_at is not None:
            from datetime import datetime, timezone

            age_min = (
                datetime.now(timezone.utc) - row.created_at
            ).total_seconds() / 60.0
            stuck = age_min > STUCK_PARSE_MINUTES
        if row.parse_status == "parsing" and not stuck:
            continue  # still within its normal window
        items.append(
            {
                "id": str(row.id),
                "profile_id": str(row.profile_id),
                "original_filename": row.original_filename,
                "parse_status": row.parse_status,
                "parser_used": row.parser_used,
                "stuck": stuck,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
        )
    return {"items": items, "stuck_after_minutes": STUCK_PARSE_MINUTES}


@router.post("/parse-failures/{resume_id}/retry")
def retry_parse(
    resume_id: UUID,
    _: AdminDep,
    db: DbDep,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """Re-run the deterministic/LLM parse pipeline for a failed resume row."""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume row not found.",
        )

    stored = Path(resume.file_path or "")
    target_path = UPLOAD_DIR / stored.name
    if not target_path.exists():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Stored file no longer exists on disk; ask the user to re-upload.",
        )

    content = target_path.read_bytes()
    resume.parse_status = "parsing"
    db.commit()

    background_tasks.add_task(
        _run_resume_parse,
        profile_id=resume.profile_id,
        file_bytes=content,
        extension=stored.suffix.lower(),
        stored_filename=stored.name,
    )
    return {
        "status": "retrying",
        "resume_id": str(resume.id),
        "profile_id": str(resume.profile_id),
    }


# ---------------------------------------------------------------------------
# Config (weights Σ=1) + model registry
# ---------------------------------------------------------------------------


@router.get("/config")
def get_config(_: AdminDep, db: DbDep) -> dict[str, Any]:
    settings = get_settings()
    weights = runtime_config.get_scoring_weights(db)
    source = (
        "system_config"
        if runtime_config.has_custom_weights(db)
        else "defaults"
    )
    return {
        "weights": [
            {
                "component": item["component"],
                "label": item["label"],
                "weight": round(weights[item["component"]], 4),
                "default": item["default"],
            }
            for item in runtime_config.component_catalog()
        ],
        "source": source,
        "sum": round(sum(weights.values()), 6),
        "llm": {
            "enabled": settings.llm_enabled,
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "has_api_key": bool(
                settings.openai_api_key or settings.gemini_api_key
            ),
            "kill_switch": "LLM_ENABLED=false",
        },
        "m4": {
            "enabled": settings.personalization_enabled,
            "learning_rate": 0.15,
            "bounds": [0.5, 2.0],
            "shrinkage_k": 10,
        },
    }


@router.get("/ranking-config")
def get_ranking_config(_: AdminDep, db: DbDep) -> dict[str, Any]:
    """External (Adzuna) ranking settings: multipliers on the learned
    criteria (1.0 = as learned), plus what the models learned and where
    their training data came from."""
    from app.services.ranking import conjoint, external
    from app.services.ranking import config as rconfig

    learned = None
    meta = external.served_meta()
    if meta is not None:
        learned = {
            "model": meta.get("model"),
            "version": meta.get("version"),
            "importance_by_criterion": meta.get("importance_by_criterion"),
            "strong_match_threshold": meta.get("strong_match_threshold"),
            "test_metrics": meta.get("test_metrics"),
        }
    return {
        "config": rconfig.get(db),
        "defaults": rconfig.DEFAULT_CONFIG,
        "fit_criteria": external.served_criteria(),
        "preference_criteria": list(rconfig.PREFERENCE_CRITERIA),
        "max_multiplier": rconfig.MAX_MULTIPLIER,
        "criteria_ranker_available": external.available(),
        "learned": learned,
        "preference_model_provenance": conjoint.provenance(),
    }


@router.put("/ranking-config")
def put_ranking_config(payload: dict[str, Any], admin: AdminDep, db: DbDep) -> dict[str, Any]:
    """Save multipliers for the agreed criteria only (0-3; unknown keys rejected)."""
    from app.services.ranking import config as rconfig

    try:
        saved = rconfig.set_config(db, payload, user_id=admin.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    return {"status": "saved", "config": saved}


@router.put("/config")
def put_config(
    payload: ConfigUpdateRequest,
    admin: AdminDep,
    db: DbDep,
) -> dict[str, Any]:
    """Persist global scoring weights — validated Σ=1, all 8 components (§7)."""
    try:
        saved = runtime_config.set_scoring_weights(
            db, payload.weights, updated_by_user_id=admin.id
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    db.commit()
    return {
        "status": "saved",
        "source": "system_config",
        "weights": {k: round(v, 4) for k, v in saved.items()},
        "sum": round(sum(saved.values()), 6),
    }


@router.get("/models")
def list_models(_: AdminDep, db: DbDep) -> dict[str, Any]:
    """Trained-artifact registry with metrics + on-disk existence check (§6)."""
    rows = db.scalars(
        select(ModelRegistry)
        .order_by(ModelRegistry.name, ModelRegistry.trained_at.desc())
    ).all()
    items: list[dict[str, Any]] = []
    for row in rows:
        exists = False
        try:
            exists = Path(row.artifact_path).exists()
        except (OSError, ValueError):
            exists = False
        items.append(
            {
                "id": str(row.id),
                "name": row.name,
                "version": row.version,
                "artifact_path": row.artifact_path,
                "artifact_exists": exists,
                "metrics": row.metrics or {},
                "active": row.active,
                "trained_at": (
                    row.trained_at.isoformat() if row.trained_at else None
                ),
            }
        )
    return {"items": items, "total": len(items)}

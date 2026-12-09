from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import EmploymentType, ExperienceLevel, JobStatus, ProficiencyLevel
from app.schemas.user import CompanySummary


class JobSkillRequirement(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    skill_name: str
    category: str | None = None
    is_required: bool = True
    importance_weight: float = 1.0
    # level the recruiter requires; None = implied by the job-level classifier
    required_proficiency: ProficiencyLevel | None = None


class JobSkillInput(BaseModel):
    skill_name: str = Field(min_length=1, max_length=100)
    is_required: bool = True
    # level the candidate must have (verified or from experience); replaces
    # importance weights in ranking. None = implied by the job-level classifier.
    required_proficiency: ProficiencyLevel | None = None
    # kept for API compatibility; not used by the shortlist model
    importance_weight: float = Field(default=1.0, ge=0.1, le=5.0)


class JobCreateRequest(BaseModel):
    company_id: UUID | None = None
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=10)
    requirements: str | None = None
    employment_type: EmploymentType = EmploymentType.FULL_TIME
    experience_level: ExperienceLevel = ExperienceLevel.MID
    location: str = Field(min_length=2, max_length=150)
    is_remote: bool = False
    salary_min: int | None = Field(default=None, ge=0)
    salary_max: int | None = Field(default=None, ge=0)
    salary_currency: str = Field(default="USD", max_length=10)
    skills: list[JobSkillInput] = []
    # canonical job-family name (unknown names are rejected); plan §5
    family: str | None = Field(default=None, max_length=100)


class JobUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=200)
    description: str | None = Field(default=None, min_length=10)
    requirements: str | None = None
    employment_type: EmploymentType | None = None
    experience_level: ExperienceLevel | None = None
    location: str | None = Field(default=None, min_length=2, max_length=150)
    is_remote: bool | None = None
    salary_min: int | None = Field(default=None, ge=0)
    salary_max: int | None = Field(default=None, ge=0)
    salary_currency: str | None = Field(default=None, max_length=10)
    status: JobStatus | None = None
    skills: list[JobSkillInput] | None = None
    # canonical job-family name ("" clears the family); plan §5
    family: str | None = Field(default=None, max_length=100)


class SkillGapSummary(BaseModel):
    """Seeker-vs-job skill comparison (only when a seeker is logged in)."""

    matched: list[str] = []
    learning: list[str] = []
    transferable: list[str] = []
    missing_required: list[str] = []
    missing_preferred: list[str] = []
    required_total: int = 0
    required_covered: int = 0


class JobDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    # str, not UUID: live Adzuna results are addressed as `adzuna-<external_id>`
    # (transient — Adzuna has no details API, cards link out to the provider).
    id: str
    # None for live results, which belong to no platform employer/company.
    company_id: UUID | None = None
    posted_by_user_id: UUID | None = None
    title: str
    description: str
    requirements: str | None = None
    employment_type: EmploymentType
    experience_level: ExperienceLevel
    location: str
    is_remote: bool
    salary_min: int | None = None
    salary_max: int | None = None
    salary_currency: str = "USD"
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    company: CompanySummary
    skills: list[JobSkillRequirement] = []
    applicant_count: int = 0
    relevance_score: float | None = None
    snippet: str | None = None
    # ---- additive Phase 1 (plan §5/§13) ----
    family: str | None = None
    project_relevance: str | None = None
    # per-seeker skill gap (search, AI search, recommendations; live jobs too)
    skill_gap: SkillGapSummary | None = None
    # Trust & safety (employer views): set when an admin removed the posting
    moderation_removed_at: datetime | None = None
    moderation_note: str | None = None
    # Distinct users with an open report on this posting (employer listing only)
    open_reports: int | None = None
    # Real posting URL (Adzuna /details/<id> or the employer's own page) so the
    # UI can send the seeker to the live opening.  None for native postings,
    # which are applied to in-app.
    external_url: str | None = None
    # "native" = posted on this platform (apply in-app, tracked);
    # "adzuna"   = live result fetched at search time (external link only).
    source: str = "native"


class JobListResponse(BaseModel):
    items: list[JobDetailResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    # live Adzuna leg: ok | no_results | unavailable | rejected | not_configured | skipped
    live_status: str = "skipped"
    live_message: str | None = None


class JobNlResponse(BaseModel):
    """NL search response (plan §17): results + the filters we parsed (§17)."""

    items: list[JobDetailResponse]
    total: int
    live_status: str = "skipped"
    live_message: str | None = None
    mode: str  # "llm" | "fts" (deterministic degrade)
    parsed_filters: dict[str, Any] = {}
    q: str

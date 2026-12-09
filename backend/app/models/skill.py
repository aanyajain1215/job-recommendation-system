from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Enum as SQLEnum, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base
from app.models.enums import ProficiencyLevel, SkillSource

if TYPE_CHECKING:
    from app.models.job import Job
    from app.models.profile import Profile
    from app.models.skill_graph import SkillAlias


class Skill(Base):
    __tablename__ = "skills"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )
    name: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        index=True,
        nullable=False,
    )
    category: Mapped[str | None] = mapped_column(
        String(100),
        index=True,
        nullable=True,
    )
    # 768-d BGE bi-encoder embedding — powers semantic/transfer similarity
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(768),
        nullable=True,
    )
    embedding_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    embedding_backend: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )
    embedding_model: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    embedding_version: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )
    embedding_dimension: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    embedding_content_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    profile_associations: Mapped[list["ProfileSkill"]] = relationship(
        "ProfileSkill",
        back_populates="skill",
        cascade="all, delete-orphan",
    )
    job_associations: Mapped[list["JobSkill"]] = relationship(
        "JobSkill",
        back_populates="skill",
        cascade="all, delete-orphan",
    )
    aliases: Mapped[list["SkillAlias"]] = relationship(
        "SkillAlias",
        back_populates="skill",
        cascade="all, delete-orphan",
    )


class ProfileSkill(Base):
    __tablename__ = "profile_skills"

    profile_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("profiles.id", ondelete="CASCADE"),
        primary_key=True,
    )
    skill_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("skills.id", ondelete="CASCADE"),
        primary_key=True,
    )
    proficiency_level: Mapped[ProficiencyLevel | None] = mapped_column(
        SQLEnum(ProficiencyLevel, name="proficiency_level", native_enum=True),
        nullable=True,
    )
    years_of_experience: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    # Experience with the skill in months (0021). NULL = "Experience not set".
    # years_of_experience is kept in step (months / 12) for older readers.
    experience_months: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Latest verification result (0021): level in assessed_proficiency_level,
    # its 0-100 IRT proficiency score and the assessment that produced it.
    verified_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    verified_assessment_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("skill_assessments.id", ondelete="SET NULL"), nullable=True
    )
    # failed attempts at the currently-targeted level since the last pass (retest rule)
    failed_attempts_at_level: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    # Assessed proficiency (Copilot skill assessment, migration 0019) — kept
    # separate from the claimed ``proficiency_level`` above, never merged.
    assessed_proficiency_level: Mapped[ProficiencyLevel | None] = mapped_column(
        SQLEnum(ProficiencyLevel, name="proficiency_level", native_enum=True),
        nullable=True,
    )
    assessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # sub-topics of the assessment questions answered wrongly (roadmap input)
    assessment_weaknesses: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    # Where the profile skill came from: "manual" | "resume"
    source: Mapped[SkillSource] = mapped_column(
        SQLEnum(SkillSource, name="profile_skill_source", native_enum=True),
        nullable=False,
        default=SkillSource.MANUAL,
        server_default="MANUAL",
    )

    # Relationships
    profile: Mapped["Profile"] = relationship("Profile", back_populates="skills")
    skill: Mapped["Skill"] = relationship("Skill", back_populates="profile_associations")


class JobSkill(Base):
    __tablename__ = "job_skills"

    job_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    skill_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("skills.id", ondelete="CASCADE"),
        primary_key=True,
    )
    is_required: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    importance_weight: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=1.0,
    )
    # Level the recruiter requires (0021). NULL = not specified: the ranker
    # then uses the level implied by the job-level classifier.
    required_proficiency: Mapped[ProficiencyLevel | None] = mapped_column(
        SQLEnum(ProficiencyLevel, name="proficiency_level", native_enum=True, create_type=False),
        nullable=True,
    )

    # Relationships
    job: Mapped["Job"] = relationship("Job", back_populates="skills")
    skill: Mapped["Skill"] = relationship("Skill", back_populates="job_associations")

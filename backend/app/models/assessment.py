"""Multiple-choice skill assessments run through the Career Copilot (migrations 0019, 0020)."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import Boolean, DateTime, Enum as SQLEnum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base
from app.models.enums import ProficiencyLevel

_LEVEL = SQLEnum(ProficiencyLevel, name="proficiency_level", native_enum=True)


class SkillAssessment(Base):
    __tablename__ = "skill_assessments"

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    profile_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("profiles.id", ondelete="CASCADE"), nullable=False
    )
    skill_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), nullable=False
    )
    conversation_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("copilot_conversations.id", ondelete="SET NULL"), nullable=True
    )
    claimed_level: Mapped[ProficiencyLevel | None] = mapped_column(_LEVEL, nullable=True)
    assessed_level: Mapped[ProficiencyLevel | None] = mapped_column(_LEVEL, nullable=True)
    # verified level of the skill when this test started (0020), to report "upgraded from X to Y"
    verified_before: Mapped[ProficiencyLevel | None] = mapped_column(_LEVEL, nullable=True)
    # in_progress | completed | abandoned
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="in_progress")
    # 1 = beginner, 2 = intermediate, 3 = advanced
    current_difficulty: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # What the attempt measured (0021), separate from the level it produced
    proficiency_score: Mapped[float | None] = mapped_column(Float, nullable=True)   # 0-100 IRT reference scale
    correct_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    question_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pass_mark: Mapped[int | None] = mapped_column(Integer, nullable=True)
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    theta: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_at_or_above: Mapped[float | None] = mapped_column(Float, nullable=True)
    scoring_method: Mapped[str | None] = mapped_column(String(12), nullable=True)   # "irt" | "pass_mark"
    weaknesses: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    items: Mapped[list["SkillAssessmentItem"]] = relationship(
        back_populates="assessment", cascade="all, delete-orphan", order_by="SkillAssessmentItem.seq"
    )
    skill = relationship("Skill")


class SkillAssessmentItem(Base):
    __tablename__ = "skill_assessment_items"

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    assessment_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("skill_assessments.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    difficulty: Mapped[int] = mapped_column(Integer, nullable=False)
    # conceptual | coding | debugging
    question_type: Mapped[str] = mapped_column(String(16), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    # MCQ (migration 0020): 4 options; the key stays server-side until answered
    options: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    correct_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chosen_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    topic: Mapped[str | None] = mapped_column(String(80), nullable=True)
    # legacy free-text assessments: [{"criterion": str, "max_points": int, "description": str}]
    rubric: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    criterion_scores: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0..1, computed in code
    feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)  # prompt-injection attempt
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    assessment: Mapped[SkillAssessment] = relationship(back_populates="items")

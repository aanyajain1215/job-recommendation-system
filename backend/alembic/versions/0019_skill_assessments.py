"""Skill assessments + assessed proficiency + employment type on experience.

* ``profile_skills``: ``assessed_proficiency_level`` / ``assessed_at`` /
  ``assessment_weaknesses`` sit next to the claimed ``proficiency_level`` —
  claimed and assessed proficiency are stored separately, never merged.
* ``experience.employment_type`` (full_time | part_time | internship |
  freelance) so internships are counted separately from professional work.
* ``skill_assessments`` / ``skill_assessment_items``: one adaptive Copilot
  assessment per row, every question with its rubric, the answer and the
  rubric scores (auditable).

Revision ID: 0019_skill_assessments
Revises: 0018_job_reports
Create Date: 2026-11-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0019_skill_assessments"
down_revision: str | None = "0018_job_reports"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PROFICIENCY = postgresql.ENUM(
    "BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT", name="proficiency_level", create_type=False
)


def upgrade() -> None:
    op.add_column("profile_skills", sa.Column("assessed_proficiency_level", PROFICIENCY, nullable=True))
    op.add_column("profile_skills", sa.Column("assessed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("profile_skills", sa.Column("assessment_weaknesses", postgresql.JSONB(), nullable=True))
    op.add_column("experience", sa.Column("employment_type", sa.String(20), nullable=True))

    op.create_table(
        "skill_assessments",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "profile_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("skill_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("skills.id", ondelete="CASCADE"), nullable=False),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("copilot_conversations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("claimed_level", PROFICIENCY, nullable=True),
        sa.Column("assessed_level", PROFICIENCY, nullable=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="in_progress"),
        sa.Column("current_difficulty", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("weaknesses", postgresql.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_skill_assessments_profile_status", "skill_assessments", ["profile_id", "status"])
    op.create_index("ix_skill_assessments_conversation", "skill_assessments", ["conversation_id"])

    op.create_table(
        "skill_assessment_items",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "assessment_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("skill_assessments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("difficulty", sa.Integer(), nullable=False),
        sa.Column("question_type", sa.String(16), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("rubric", postgresql.JSONB(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=True),
        sa.Column("criterion_scores", postgresql.JSONB(), nullable=True),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("feedback", sa.Text(), nullable=True),
        sa.Column("flagged", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("answered_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_skill_assessment_items_assessment_seq", "skill_assessment_items", ["assessment_id", "seq"])


def downgrade() -> None:
    op.drop_index("ix_skill_assessment_items_assessment_seq", table_name="skill_assessment_items")
    op.drop_table("skill_assessment_items")
    op.drop_index("ix_skill_assessments_conversation", table_name="skill_assessments")
    op.drop_index("ix_skill_assessments_profile_status", table_name="skill_assessments")
    op.drop_table("skill_assessments")
    op.drop_column("experience", "employment_type")
    op.drop_column("profile_skills", "assessment_weaknesses")
    op.drop_column("profile_skills", "assessed_at")
    op.drop_column("profile_skills", "assessed_proficiency_level")

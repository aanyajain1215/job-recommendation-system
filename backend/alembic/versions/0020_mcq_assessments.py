"""Skill assessments become multiple choice.

* ``skill_assessment_items``: ``options`` (4 strings), ``correct_index`` (the
  key, never sent to the client before the question is answered),
  ``chosen_index``, ``explanation`` and ``topic`` (sub-topic, used for the
  "work on" list). ``rubric`` becomes nullable - only legacy free-text items
  have one.
* ``skill_assessments.verified_before``: the skill's verified level when the
  test started, so the user is told the level of every test and whether
  (and from which level to which) they were upgraded.
* Assessments still in progress were free-text and cannot be answered as MCQ,
  so they are marked abandoned. Completed ones (and verified levels) are kept.

Revision ID: 0020_mcq_assessments
Revises: 0019_skill_assessments
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0020_mcq_assessments"
down_revision: str | None = "0019_skill_assessments"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("skill_assessment_items", sa.Column("options", postgresql.JSONB(), nullable=True))
    op.add_column("skill_assessment_items", sa.Column("correct_index", sa.Integer(), nullable=True))
    op.add_column("skill_assessment_items", sa.Column("chosen_index", sa.Integer(), nullable=True))
    op.add_column("skill_assessment_items", sa.Column("explanation", sa.Text(), nullable=True))
    op.add_column("skill_assessment_items", sa.Column("topic", sa.String(80), nullable=True))
    op.alter_column("skill_assessment_items", "rubric", existing_type=postgresql.JSONB(), nullable=True)
    op.add_column(
        "skill_assessments",
        sa.Column(
            "verified_before",
            postgresql.ENUM(name="proficiency_level", create_type=False),
            nullable=True,
        ),
    )
    op.execute("UPDATE skill_assessments SET status = 'abandoned' WHERE status = 'in_progress'")


def downgrade() -> None:
    op.drop_column("skill_assessments", "verified_before")
    op.execute("DELETE FROM skill_assessment_items WHERE rubric IS NULL")
    op.alter_column("skill_assessment_items", "rubric", existing_type=postgresql.JSONB(), nullable=False)
    for col in ("topic", "explanation", "chosen_index", "correct_index", "options"):
        op.drop_column("skill_assessment_items", col)

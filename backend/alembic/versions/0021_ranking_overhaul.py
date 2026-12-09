"""Ranking overhaul: eligibility, career goals, experience in months, verified
skill scores and recruiter-required proficiency.

Additive only: no column or row is dropped, and every old column keeps being
written by the application, so the previous release still runs on this schema.

profiles
  * graduation_year (+ _source: 'resume' | 'user'), education_level
    (+ _source): eligibility inputs, auto-filled from the resume, never
    overwritten once the user edits them.
  * preferred_employment_types, preferred_work_modes (JSONB lists): career
    goals. preferred_work_modes is backfilled from the single
    preferred_work_mode.
profile_skills
  * experience_months: experience with the skill; backfilled from
    years_of_experience (x12). NULL = "Experience not set".
  * verified_score (0-100 IRT proficiency score of the latest result),
    verified_assessment_id, plus failed_attempts_at_level for the retest rule.
skill_assessments
  * proficiency_score, correct_count, question_count, pass_mark, passed,
    theta, p_at_or_above, scoring_method: what was measured, stored
    separately from the level.
job_skills
  * required_proficiency: the level the recruiter asks for (replaces the
    numeric importance weight in the posting UI; importance_weight is kept).

Revision ID: 0021_ranking_overhaul
Revises: 0020_mcq_assessments
Create Date: 2026-12-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0021_ranking_overhaul"
down_revision: str | None = "0020_mcq_assessments"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_LEVEL = postgresql.ENUM(name="proficiency_level", create_type=False)


def upgrade() -> None:
    # --- profiles -------------------------------------------------------------
    op.add_column("profiles", sa.Column("graduation_year", sa.Integer(), nullable=True))
    op.add_column("profiles", sa.Column("graduation_year_source", sa.String(10), nullable=True))
    op.add_column("profiles", sa.Column("education_level", sa.String(20), nullable=True))
    op.add_column("profiles", sa.Column("education_level_source", sa.String(10), nullable=True))
    op.add_column("profiles", sa.Column("preferred_employment_types", postgresql.JSONB(), nullable=True))
    op.add_column("profiles", sa.Column("preferred_work_modes", postgresql.JSONB(), nullable=True))
    op.create_check_constraint(
        "ck_profiles_graduation_year", "profiles", "graduation_year IS NULL OR graduation_year BETWEEN 1950 AND 2100"
    )
    # graduation year from the structured education rows (latest), marked as derived from the resume
    op.execute(
        """
        UPDATE profiles p SET graduation_year = e.y, graduation_year_source = 'resume'
        FROM (SELECT profile_id, max(grad_year) AS y FROM education WHERE grad_year IS NOT NULL GROUP BY profile_id) e
        WHERE e.profile_id = p.id AND p.graduation_year IS NULL
        """
    )
    op.execute(
        """
        UPDATE profiles SET preferred_work_modes = jsonb_build_array(lower(preferred_work_mode::text))
        WHERE preferred_work_mode IS NOT NULL AND preferred_work_modes IS NULL
        """
    )

    # --- profile_skills ---------------------------------------------------------
    op.add_column("profile_skills", sa.Column("experience_months", sa.Integer(), nullable=True))
    op.add_column("profile_skills", sa.Column("verified_score", sa.Float(), nullable=True))
    op.add_column(
        "profile_skills",
        sa.Column(
            "verified_assessment_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("skill_assessments.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "profile_skills",
        sa.Column("failed_attempts_at_level", sa.Integer(), nullable=False, server_default="0"),
    )
    op.create_check_constraint(
        "ck_profile_skills_experience_months", "profile_skills",
        "experience_months IS NULL OR experience_months BETWEEN 0 AND 720",
    )
    op.execute(
        """
        UPDATE profile_skills SET experience_months = LEAST(720, GREATEST(0, round(years_of_experience * 12)))::int
        WHERE years_of_experience IS NOT NULL AND experience_months IS NULL
        """
    )

    # --- skill_assessments ------------------------------------------------------
    op.add_column("skill_assessments", sa.Column("proficiency_score", sa.Float(), nullable=True))
    op.add_column("skill_assessments", sa.Column("correct_count", sa.Integer(), nullable=True))
    op.add_column("skill_assessments", sa.Column("question_count", sa.Integer(), nullable=True))
    op.add_column("skill_assessments", sa.Column("pass_mark", sa.Integer(), nullable=True))
    op.add_column("skill_assessments", sa.Column("passed", sa.Boolean(), nullable=True))
    op.add_column("skill_assessments", sa.Column("theta", sa.Float(), nullable=True))
    op.add_column("skill_assessments", sa.Column("p_at_or_above", sa.Float(), nullable=True))
    op.add_column("skill_assessments", sa.Column("scoring_method", sa.String(12), nullable=True))
    # completed MCQ attempts: counts are recoverable exactly from their items
    op.execute(
        """
        UPDATE skill_assessments a SET
            correct_count = s.correct, question_count = s.asked
        FROM (
            SELECT assessment_id, count(*) AS asked,
                   sum(CASE WHEN chosen_index = correct_index THEN 1 ELSE 0 END) AS correct
            FROM skill_assessment_items
            WHERE chosen_index IS NOT NULL AND correct_index IS NOT NULL
            GROUP BY assessment_id
        ) s
        WHERE s.assessment_id = a.id AND a.status = 'completed'
        """
    )
    # link each verified skill to the assessment that produced its level (latest completed one)
    op.execute(
        """
        UPDATE profile_skills ps SET verified_assessment_id = a.id
        FROM (
            SELECT DISTINCT ON (profile_id, skill_id) id, profile_id, skill_id
            FROM skill_assessments WHERE status = 'completed'
            ORDER BY profile_id, skill_id, completed_at DESC NULLS LAST
        ) a
        WHERE a.profile_id = ps.profile_id AND a.skill_id = ps.skill_id
          AND ps.assessed_proficiency_level IS NOT NULL AND ps.verified_assessment_id IS NULL
        """
    )

    # --- job_skills -----------------------------------------------------------------
    op.add_column("job_skills", sa.Column("required_proficiency", _LEVEL, nullable=True))


def downgrade() -> None:
    op.drop_column("job_skills", "required_proficiency")
    for col in ("scoring_method", "p_at_or_above", "theta", "passed", "pass_mark", "question_count",
                "correct_count", "proficiency_score"):
        op.drop_column("skill_assessments", col)
    op.drop_constraint("ck_profile_skills_experience_months", "profile_skills", type_="check")
    for col in ("failed_attempts_at_level", "verified_assessment_id", "verified_score", "experience_months"):
        op.drop_column("profile_skills", col)
    op.drop_constraint("ck_profiles_graduation_year", "profiles", type_="check")
    for col in ("preferred_work_modes", "preferred_employment_types", "education_level_source", "education_level",
                "graduation_year_source", "graduation_year"):
        op.drop_column("profiles", col)

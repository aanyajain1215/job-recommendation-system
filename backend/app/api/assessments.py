"""Skill assessments (multiple choice, auto-graded). Also reachable through the Copilot chat.

POST /assessments                     start {skill} -> first question
POST /assessments/{id}/answer         {answer} -> grade + next question or result
POST /assessments/{id}/abandon
GET  /assessments                     history (newest first)
"""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import require_roles
from app.core.db import get_db
from app.core.rate_limit import rate_limited
from app.models.enums import UserRole
from app.models.user import User
from app.services import assessment as svc

router = APIRouter(prefix="/assessments", tags=["assessments"])
Seeker = Annotated[User, Depends(require_roles(UserRole.JOB_SEEKER))]
Db = Annotated[Session, Depends(get_db)]


class StartIn(BaseModel):
    skill: str = Field(min_length=1, max_length=80)
    # optional: test at this level instead of the claimed one
    level: str | None = Field(default=None, max_length=20)


class AnswerIn(BaseModel):
    answer: str = Field(min_length=1, max_length=svc.MAX_ANSWER_CHARS)


def _http(exc: svc.AssessmentError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=str(exc))


@router.post("", dependencies=[Depends(rate_limited("assessment"))])
def start_assessment(payload: StartIn, user: Seeker, db: Db) -> dict[str, Any]:
    try:
        return svc.start(db, user.id, payload.skill, level=payload.level)
    except svc.AssessmentError as exc:
        raise _http(exc) from exc


@router.post("/{assessment_id}/answer", dependencies=[Depends(rate_limited("assessment"))])
def answer_assessment(assessment_id: UUID, payload: AnswerIn, user: Seeker, db: Db) -> dict[str, Any]:
    try:
        return svc.answer(db, user.id, assessment_id, payload.answer)
    except svc.AssessmentError as exc:
        raise _http(exc) from exc


@router.post("/{assessment_id}/abandon")
def abandon_assessment(assessment_id: UUID, user: Seeker, db: Db) -> dict[str, Any]:
    try:
        return svc.abandon(db, user.id, assessment_id)
    except svc.AssessmentError as exc:
        raise _http(exc) from exc


@router.get("")
def list_assessments(user: Seeker, db: Db) -> list[dict[str, Any]]:
    try:
        return svc.history(db, user.id)
    except svc.AssessmentError as exc:
        raise _http(exc) from exc

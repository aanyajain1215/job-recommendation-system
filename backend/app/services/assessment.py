"""Multiple-choice skill verification (Career Copilot).

Flow
----
1. ``start``: the user verifies a skill on their profile at a level they pick
   (beginner .. expert). Default: their current verified level (re-verify),
   else the level their experience implies, else intermediate.
2. ``QUESTIONS_PER_TEST`` (8) 4-option questions, all at that level, two of
   each type (basics, find-the-output, tricky concept, pick-the-right-code),
   matching the design the IRT model was fitted on.
3. ``answer``: the pick is compared with the stored key (no LLM judging).
4. Scoring (app.services.irt): an explanatory IRT model turns the answers into
   an ability estimate. The attempt passes when that ability reaches the
   level's standard (expected 5 of 8 correct at that level); harder question
   types count for more. Its 0-100 proficiency score is on one scale across
   levels. Without fitted IRT parameters the 5-of-8 pass mark decides.
5. Outcome (``decide``), the latest result always counts:
   * pass above the current verified level -> upgraded to the tested level;
   * fail ABOVE the current level -> the earlier verified level stays;
   * fail AT or BELOW the current level -> first time: the level stays and
     the user is warned; second failure in a row -> the level moves to what
     the answers support (IRT), possibly none;
   * no earlier level: pass -> verified at the tested level; fail -> the
     highest lower level the answers support (IRT), else not verified.
   The proficiency score of the latest attempt is stored either way.

The LLM only writes the questions. Each one is schema-validated, then solved
again by the LLM without the key; a question whose key the solver disagrees
with is regenerated (one retry). Options are shuffled in code so the correct
letter is uniformly spread. The key never leaves the server until the
question is answered.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.assessment import SkillAssessment, SkillAssessmentItem
from app.models.enums import ProficiencyLevel
from app.models.profile import Profile
from app.models.skill import ProfileSkill

log = logging.getLogger(__name__)

from app.services import irt  # noqa: E402

MAX_QUESTIONS = irt.QUESTIONS_PER_TEST          # 8
PASS_MARK = irt.PASS_MARK                       # 5 of 8 (fallback rule; IRT uses the same standard)
PASS_SCORE = PASS_MARK / MAX_QUESTIONS          # kept for older readers
MAX_ANSWER_CHARS = 600
LETTERS = "ABCD"
# One entry per question, in order: two of each type (the IRT reference design).
QUESTION_PLAN = ("basics", "output", "tricky", "scenario", "basics", "output", "tricky", "scenario")
LEVEL_BY_DIFFICULTY = {
    1: ProficiencyLevel.BEGINNER, 2: ProficiencyLevel.INTERMEDIATE, 3: ProficiencyLevel.ADVANCED, 4: ProficiencyLevel.EXPERT,
}
DIFFICULTY_BY_LEVEL = {lvl: d for d, lvl in LEVEL_BY_DIFFICULTY.items()}
DIFFICULTY_LABEL = {1: "beginner", 2: "intermediate", 3: "advanced", 4: "expert"}
TYPE_LABEL = {
    "basics": "Basics",
    "output": "Find the output",
    "tricky": "Tricky concept",
    "scenario": "Pick the right code",
}


MAX_WEAKNESSES = 4
_WEAK_PREFIX = re.compile(
    r"^(?:(?:the\s+)?candidate\s+)?(?:failed|did\s*n[o']t|unable|could\s*n[o']t|was\s+unable|missed|missing|"
    r"lacks?|lacked|lack\s+of|no|not|incorrect(?:ly)?|wrong(?:ly)?|poor|weak|limited|insufficient)\b"
    r"(?:\s+to)?(?:\s+(?:explain|discuss|identify|provide|mention|describe|address|understand|handle|"
    r"cover|apply|use|implement|recogni[sz]e|show|give|fix|demonstrate|grasp))?"
    r"(?:\s+(?:of|on|about|with))?(?:\s+(?:the|a|an|any|how|why|what))*\s*",
    re.I,
)


def short_topic(text: str) -> str | None:
    """'Failed to explain cluster geometry and noise handling' -> 'Cluster geometry and noise handling'.
    Keeps weak areas as short topic names, never sentences."""
    t = re.sub(r"\([^)]*\)", "", str(text or "")).strip()
    t = re.split(r"[.;:,]|\s+-\s+|\s+(?:due to|because|when|such as|e\.g\.)\s+", t, maxsplit=1)[0]
    t = _WEAK_PREFIX.sub("", t).strip(" -&")
    words = t.split()
    if len(words) > 5:
        t = " ".join(words[:5])
    if len(t) < 3:
        return None
    return t[0].upper() + t[1:]


def clean_weaknesses(items: list[str] | None) -> list[str]:
    seen: dict[str, str] = {}
    for raw in items or []:
        topic = short_topic(raw)
        key = re.sub(r"\s*&\s*", " and ", (topic or "").lower())
        if topic and key not in seen:
            seen[key] = topic
    return list(seen.values())[:MAX_WEAKNESSES]


class AssessmentError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# LLM contracts (validated)
# ---------------------------------------------------------------------------

# Options that point at other options break once the options are shuffled.
_POSITIONAL = re.compile(
    r"\b(?:all|none|both)\s+of\s+the\s+(?:above|options)\b|\bboth\s+[A-D]\s+and\s+[A-D]\b|\boption\s+[A-D]\b",
    re.I,
)


class GeneratedMCQ(BaseModel):
    question: str = Field(min_length=15, max_length=2500)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_option: Literal["A", "B", "C", "D"]
    explanation: str = Field(min_length=5, max_length=700)
    topic: str = Field(min_length=2, max_length=80)

    @field_validator("question")
    @classmethod
    def _no_answer_leak(cls, v: str) -> str:
        if re.search(r"\b(answer|solution)\s*:", v, re.I):
            raise ValueError("question must not include its answer")
        return v.strip()

    @field_validator("options")
    @classmethod
    def _clean_options(cls, v: list[str]) -> list[str]:
        out = [re.sub(r"^\s*\(?[A-Da-d][).:]\s+", "", o).strip() for o in v]  # drop "A) " prefixes
        if any(not o or len(o) > 800 for o in out):
            raise ValueError("each option must be 1-800 characters")
        if len({re.sub(r"\s+", " ", o).lower() for o in out}) != 4:
            raise ValueError("options must be distinct")
        if any(_POSITIONAL.search(o) for o in out):
            raise ValueError("options must not refer to other options")
        return out


class SolvedMCQ(BaseModel):
    answer: Literal["A", "B", "C", "D"]


class _Draft(BaseModel):
    """A generated question after shuffling (key as index)."""

    question: str
    options: list[str]
    correct_index: int
    explanation: str
    topic: str

    @model_validator(mode="after")
    def _key_in_range(self) -> "_Draft":
        if not 0 <= self.correct_index < len(self.options):
            raise ValueError("bad key")
        return self


def _provider():
    from app.services.llm.provider import get_provider  # noqa: PLC0415

    provider = get_provider()
    if provider is None:
        raise AssessmentError("Skill assessments need the AI service, which is unavailable right now.", 503)
    return provider


_KIND = {
    "basics": "a BASICS question: a core fact or definition every {level} user of {skill} must know. "
              "No code needed.",
    "output": "a FIND-THE-OUTPUT question: show a short {skill} code snippet (max 12 lines, in a ``` code "
              "block inside the question) and ask what it prints/returns. Options are the possible outputs "
              "(include one 'raises an error' style option only if plausible). If {skill} is not a "
              "programming skill, use a concrete worked example instead (a formula, query, config or "
              "calculation) and ask for its result.",
    "tricky": "a TRICKY CONCEPT question: a theory question about a common misconception, edge case or "
              "subtle rule of {skill}, where the wrong options sound right to someone with shallow knowledge.",
    "scenario": "a PICK-THE-RIGHT-CODE question: describe a short practical situation, then each of the 4 "
                "options is a short code snippet (max 6 lines each); exactly one is the most suitable "
                "(correct AND appropriate). Wrong options must have a real flaw (bug, wrong behaviour, "
                "clearly worse approach). If {skill} is not a programming skill, options are concrete "
                "approaches/commands instead of code.",
}


def _question_prompt(skill: str, difficulty: int, qtype: str, asked: list[str], seed: int = 0) -> str:
    previous = "\n".join(f"- {q[:160]}" for q in asked) or "(none)"
    level = DIFFICULTY_LABEL[difficulty]
    # the seed makes every request distinct (no cached repeats across users or retries)
    return f"""You write multiple-choice questions to verify a candidate's skill level.
Variation seed: {seed} (use it to pick a fresh sub-topic and example).

Skill: {skill}
Level: {level} ({difficulty} of 4) - match this difficulty exactly.
Write {_KIND[qtype].format(skill=skill, level=level)}

Rules:
- Exactly 4 options, exactly ONE correct. Distractors must be plausible, similar in length and style.
- No "all/none of the above", no "both A and B", no option that refers to another option.
- Do not put the answer or hints in the question.
- Stay on a different sub-topic from these earlier questions:
{previous}
- "topic": the {skill} sub-topic this tests, 2-4 words (e.g. "list slicing", "mutable defaults").
- "explanation": 1-2 sentences on why the correct option is right.

Return JSON: {{"question": "...", "options": ["...", "...", "...", "..."], "correct_option": "A",
"explanation": "...", "topic": "..."}}"""


def _solve_prompt(skill: str, question: str, options: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(options))
    return f"""Answer this {skill} multiple-choice question. Work it out carefully (trace any code exactly),
then give only the letter of the single correct option.

{question}

{opts}

Return JSON: {{"answer": "A"}}"""


def _shuffle(out: GeneratedMCQ, rng: random.Random) -> _Draft:
    order = list(range(4))
    rng.shuffle(order)
    key = LETTERS.index(out.correct_option)
    return _Draft(
        question=out.question,
        options=[out.options[i] for i in order],
        correct_index=order.index(key),
        explanation=out.explanation.strip(),
        topic=out.topic.strip(),
    )


def _generate(skill: str, difficulty: int, qtype: str, asked: list[str], rng: random.Random) -> _Draft:
    """Generate one MCQ; regenerate once if an independent solve disagrees with the key."""
    provider = _provider()
    draft: _Draft | None = None
    for attempt in range(2):
        try:
            out, _usage = provider.complete_json(
                GeneratedMCQ,
                _question_prompt(skill, difficulty, qtype, asked, seed=rng.randrange(1_000_000)),
                max_tokens=1200,
                route="skill_assessment_question",
            )
        except AssessmentError:
            raise
        except Exception:  # noqa: BLE001 - malformed question: try once more
            log.warning("assessment question generation failed (attempt %d)", attempt + 1, exc_info=True)
            if draft is not None or attempt == 1:
                break
            continue
        draft = _shuffle(out, rng)
        try:
            solved, _usage = provider.complete_json(
                SolvedMCQ,
                _solve_prompt(skill, draft.question, draft.options),
                max_tokens=600,
                route="skill_assessment_check",
            )
        except Exception:  # noqa: BLE001 - the check is best-effort
            log.warning("assessment key check failed; keeping the question", exc_info=True)
            return draft
        if LETTERS.index(solved.answer) == draft.correct_index:
            return draft
        log.info("assessment key disputed (attempt %d, %s/%s); regenerating", attempt + 1, skill, qtype)
    if draft is None:
        raise AssessmentError("Could not prepare the next question right now. Please try again.", 503)
    return draft


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _profile(db: Session, user_id: UUID) -> Profile:
    profile = db.scalar(
        select(Profile)
        .where(Profile.user_id == user_id)
        .options(selectinload(Profile.skills).selectinload(ProfileSkill.skill))
    )
    if profile is None:
        raise AssessmentError("Create your profile first.", 404)
    return profile


def _profile_skill(profile: Profile, skill_name: str) -> ProfileSkill:
    key = (skill_name or "").lower().strip()
    if not key:
        raise AssessmentError("Tell me which skill to assess.", 422)
    for ps in profile.skills or []:
        if ps.skill is not None and ps.skill.name.lower().strip() == key:
            return ps
    raise AssessmentError(
        f"'{skill_name}' is not on your profile. Add it to your skills first, then I can verify it.", 404
    )


def active_assessment(db: Session, profile_id: UUID, conversation_id: UUID | None = None) -> SkillAssessment | None:
    q = select(SkillAssessment).where(
        SkillAssessment.profile_id == profile_id, SkillAssessment.status == "in_progress"
    )
    if conversation_id is not None:
        q = q.where(SkillAssessment.conversation_id == conversation_id)
    return db.scalar(
        q.options(selectinload(SkillAssessment.items), selectinload(SkillAssessment.skill))
        .order_by(SkillAssessment.created_at.desc())
        .limit(1)
    )


def _next_question(db: Session, assessment: SkillAssessment, skill: str) -> SkillAssessmentItem:
    seq = len(assessment.items) + 1
    qtype = QUESTION_PLAN[(seq - 1) % len(QUESTION_PLAN)]
    difficulty = assessment.current_difficulty
    asked = [f"[{i.topic}] {i.question}" for i in assessment.items]
    draft = _generate(skill, difficulty, qtype, asked, random.Random())
    item = SkillAssessmentItem(
        assessment_id=assessment.id,
        seq=seq,
        difficulty=difficulty,
        question_type=qtype,
        question=draft.question,
        options=draft.options,
        correct_index=draft.correct_index,
        explanation=draft.explanation,
        topic=draft.topic[:80],
    )
    assessment.items.append(item)
    db.flush()
    return item


_CHOICE = re.compile(
    r"^\W*(?:(?:my\s+)?(?:option|answer|ans|choice)\s*(?:is)?\s*[:\-]?\s*)?\(?([abcd])\)?\W*$", re.I
)
_CHOICE_IN_TEXT = re.compile(r"\b(?:option|answer|choice)\s*(?:is\s*)?[:\-]?\s*\(?([abcd])\b", re.I)


def parse_choice(text: str, options: list[str]) -> int | None:
    """'B', 'b)', '(c)', 'option d', 'answer: a', '2' or the exact option text -> index."""
    t = (text or "").strip()
    if m := _CHOICE.match(t):
        return LETTERS.index(m.group(1).upper())
    if t in {"1", "2", "3", "4"}:
        return int(t) - 1
    if m := _CHOICE_IN_TEXT.search(t):
        return LETTERS.index(m.group(1).upper())
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    for i, opt in enumerate(options):
        if norm(opt) == norm(t):
            return i
    return None


def parse_level(level: str | None) -> int | None:
    """'Advanced' / 'expert level' -> 3 / 4; None when not a level name."""
    key = (level or "").lower().replace("level", "").strip()
    for diff, label in DIFFICULTY_LABEL.items():
        if key == label:
            return diff
    return None


def attempt_responses(items: list[SkillAssessmentItem]) -> list[irt.Response]:
    return [irt.Response(int(i.difficulty), i.question_type, i.chosen_index == i.correct_index)
            for i in items if i.chosen_index is not None and i.correct_index is not None]


def supported_level(result: irt.AttemptResult, tested: int, params: irt.IrtParams | None) -> int | None:
    """Highest level <= tested whose standard the attempt's ability estimate
    reaches (IRT only: questions at one level still measure ability)."""
    if params is None or result.method != "irt":
        return tested if result.passed else None
    tau = irt.thresholds(params)
    reached = [lvl for lvl in range(1, tested + 1) if result.theta >= tau[lvl - 1]]
    return max(reached) if reached else None


@dataclass
class Outcome:
    level: ProficiencyLevel | None
    failed_attempts: int
    change: str          # "up" | "same" | "kept" | "warning" | "down" | "new" | "none"
    note: str


def decide(current: ProficiencyLevel | None, failed_attempts: int, tested: int,
           result: irt.AttemptResult, params: irt.IrtParams | None, skill: str = "this skill") -> Outcome:
    """Verified level after an attempt (rules in the module docstring)."""
    cur = DIFFICULTY_BY_LEVEL.get(current) if current else None
    name = DIFFICULTY_LABEL[tested].capitalize()
    if result.passed:
        if cur is None:
            return Outcome(LEVEL_BY_DIFFICULTY[tested], 0, "new", f"Verified at {name}.")
        if tested > cur:
            return Outcome(LEVEL_BY_DIFFICULTY[tested], 0, "up",
                           f"Level upgraded: your verified {skill} level went from {_cap(current)} to {name}.")
        return Outcome(current, 0, "same", f"Passed. Your verified {skill} level stays {_cap(current)}.")
    if cur is not None and tested > cur:
        return Outcome(current, failed_attempts, "kept",
                       f"Not passed at {name}. Your verified {skill} level stays {_cap(current)}: "
                       "a harder test never lowers a level you already verified.")
    if cur is not None:
        if failed_attempts + 1 < 2:
            return Outcome(current, failed_attempts + 1, "warning",
                           f"Not passed at {name}. Your verified {skill} level stays {_cap(current)} for now; "
                           f"if the next {name}-or-lower test is not passed either, the level will be updated "
                           "to what your answers show.")
        lvl = supported_level(result, min(tested, cur), params)
        new = LEVEL_BY_DIFFICULTY[lvl] if lvl else None
        if new == current:
            return Outcome(current, 0, "same", f"Your verified {skill} level stays {_cap(current)}.")
        return Outcome(new, 0, "down",
                       f"Second test in a row not passed: your verified {skill} level is now "
                       f"{_cap(new) if new else 'not verified'}.")
    lvl = supported_level(result, tested - 1, params) if tested > 1 else None
    if lvl:
        return Outcome(LEVEL_BY_DIFFICULTY[lvl], 0, "new",
                       f"Not passed at {name}, but your answers show {DIFFICULTY_LABEL[lvl].capitalize()} level: "
                       f"verified at {DIFFICULTY_LABEL[lvl].capitalize()}.")
    return Outcome(None, 0, "none", f"Not passed at {name}. {skill} stays unverified; you can try again any time.")


def upgrade_offer(assessment: SkillAssessment) -> str | None:
    """After a passed test below expert, offer the next level (the user decides)."""
    if assessment.status != "completed" or not assessment.passed:
        return None
    if assessment.current_difficulty >= 4:
        return None
    return DIFFICULTY_LABEL[assessment.current_difficulty + 1]


def _cap(level: ProficiencyLevel | str | None) -> str:
    value = level.value if isinstance(level, ProficiencyLevel) else (level or "")
    return value.capitalize()


def level_context(assessment: SkillAssessment) -> dict[str, Any]:
    """The test's level relative to the current verified level, shown at the
    start of every test, plus the outcome once it is finished."""
    skill = assessment.skill.name if assessment.skill else "this skill"
    target = assessment.current_difficulty
    tested = DIFFICULTY_LABEL[target].capitalize()
    before = assessment.verified_before
    before_diff = DIFFICULTY_BY_LEVEL.get(before) if before else None
    if before_diff is None:
        kind, note = "first", f"This test is at {tested} level. {skill} is not verified yet."
    elif target > before_diff:
        kind = "upgrade"
        note = (f"Upgrade test: moving up from {_cap(before)} to {tested}. If you do not pass, "
                f"your verified {_cap(before)} level stays.")
    elif target == before_diff:
        kind = "reverify"
        note = (f"Re-verification at your current level, {tested}. Not passing once keeps the level "
                "(with a warning); not passing twice in a row updates it to what your answers show.")
    else:
        kind = "lower"
        note = (f"This test is at {tested}, below your verified {_cap(before)}. Passing keeps {_cap(before)}; "
                "not passing counts as a failed re-verification.")
    ctx: dict[str, Any] = {
        "test_kind": kind,
        "upgraded_from": _cap(before) if kind == "upgrade" else None,
        "verified_before": before.value if before else None,
        "level_note": note,
        "pass_mark": PASS_MARK,
    }
    return ctx


def _letter(index: int | None) -> str | None:
    return LETTERS[index] if index is not None and 0 <= index < 4 else None


def _view(assessment: SkillAssessment, item: SkillAssessmentItem | None = None) -> dict[str, Any]:
    """Client view. The answer key of an unanswered question is never included."""
    data: dict[str, Any] = {
        "assessment_id": str(assessment.id),
        "skill": assessment.skill.name if assessment.skill else None,
        "status": assessment.status,
        "claimed_level": assessment.claimed_level.value if assessment.claimed_level else None,
        "level": DIFFICULTY_LABEL[assessment.current_difficulty],  # every question is at this level
        "question_number": len(assessment.items),
        "total_questions": assessment.question_count or MAX_QUESTIONS,
        **level_context(assessment),
    }
    if item is not None:
        data.update(
            {
                "question": item.question,
                "question_type": item.question_type,
                "question_label": TYPE_LABEL.get(item.question_type, item.question_type),
                "difficulty": DIFFICULTY_LABEL[item.difficulty],
                "options": list(item.options or []),
            }
        )
    if assessment.status == "completed":
        data.update(
            {
                "assessed_level": assessment.assessed_level.value if assessment.assessed_level else None,
                "score": assessment.score,
                "proficiency_score": assessment.proficiency_score,
                "correct_count": assessment.correct_count
                if assessment.correct_count is not None
                else sum(1 for i in assessment.items if (i.score or 0) >= 1),
                "question_count": assessment.question_count or len(assessment.items),
                "passed": assessment.passed if assessment.passed is not None
                else float(assessment.score or 0) >= PASS_SCORE,
                "pass_mark": assessment.pass_mark or PASS_MARK,
                "pass_score": PASS_SCORE,
                "confidence": assessment.p_at_or_above,
                "scoring_method": assessment.scoring_method or "pass_mark",
                "outcome_note": _outcome_note(assessment),
                "upgrade_to": upgrade_offer(assessment),
                "weaknesses": clean_weaknesses(assessment.weaknesses),
                "per_question": [
                    {
                        "seq": i.seq,
                        "type": i.question_type,
                        "label": TYPE_LABEL.get(i.question_type, i.question_type),
                        "difficulty": DIFFICULTY_LABEL[i.difficulty],
                        "score": i.score,
                        "correct": (i.score or 0) >= 1,
                        "topic": i.topic,
                        "chosen": _letter(i.chosen_index),
                        "answer": _letter(i.correct_index),
                    }
                    for i in assessment.items
                ],
            }
        )
    return data


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def start(
    db: Session,
    user_id: UUID,
    skill_name: str,
    conversation_id: UUID | None = None,
    level: str | None = None,
) -> dict[str, Any]:
    """Start a test at the claimed level, or at ``level`` when given (e.g. the
    harder test offered after a very high score)."""
    from app.services.skill_evidence import experience_level  # noqa: PLC0415

    profile = _profile(db, user_id)
    ps = _profile_skill(profile, skill_name)
    target = parse_level(level) if level else None
    if level and target is None:
        raise AssessmentError("Level must be beginner, intermediate, advanced or expert.", 422)
    # one assessment at a time per user
    for running in db.scalars(
        select(SkillAssessment).where(SkillAssessment.profile_id == profile.id, SkillAssessment.status == "in_progress")
    ).all():
        running.status = "abandoned"
    from_experience = experience_level(ps.experience_months)
    default = ps.assessed_proficiency_level or from_experience or ProficiencyLevel.INTERMEDIATE
    assessment = SkillAssessment(
        profile_id=profile.id,
        skill_id=ps.skill_id,
        conversation_id=conversation_id,
        claimed_level=from_experience,  # the level experience implied when the test started (history)
        verified_before=ps.assessed_proficiency_level,
        status="in_progress",
        current_difficulty=target or DIFFICULTY_BY_LEVEL[default],
        question_count=MAX_QUESTIONS,
        pass_mark=PASS_MARK,
    )
    db.add(assessment)
    db.flush()
    db.refresh(assessment, attribute_names=["items", "skill"])
    try:
        item = _next_question(db, assessment, ps.skill.name)
    except Exception:
        db.rollback()
        raise
    db.commit()
    return _view(assessment, item)


def answer(db: Session, user_id: UUID, assessment_id: UUID, text: str) -> dict[str, Any]:
    profile = _profile(db, user_id)
    assessment = db.scalar(
        select(SkillAssessment)
        .where(SkillAssessment.id == assessment_id, SkillAssessment.profile_id == profile.id)
        .options(selectinload(SkillAssessment.items), selectinload(SkillAssessment.skill))
    )
    if assessment is None:
        raise AssessmentError("Assessment not found.", 404)
    if assessment.status != "in_progress":
        raise AssessmentError("This assessment is already finished.", 409)
    item = next((i for i in assessment.items if i.answer is None), None)
    if item is None or item.correct_index is None:
        raise AssessmentError("No open question.", 409)

    clean = (text or "").strip()[:MAX_ANSWER_CHARS]
    chosen = parse_choice(clean, list(item.options or []))
    if chosen is None:
        raise AssessmentError("Pick one option: reply A, B, C or D (or 'stop' to end the assessment).", 422)

    correct = chosen == item.correct_index
    item.answer = LETTERS[chosen]
    item.chosen_index = chosen
    item.answered_at = datetime.now(timezone.utc)
    item.score = 1.0 if correct else 0.0
    item.feedback = item.explanation
    if not correct and item.topic:
        assessment.weaknesses = clean_weaknesses((assessment.weaknesses or []) + [item.topic])

    graded_view = {
        "last_score": item.score,
        "last_correct": correct,
        "last_chosen": LETTERS[chosen],
        "last_answer": LETTERS[item.correct_index],
        "last_answer_text": (item.options or [""] * 4)[item.correct_index],
        "last_feedback": item.explanation,
    }

    if len(assessment.items) >= (assessment.question_count or MAX_QUESTIONS):
        out = _complete(db, profile, assessment)
        db.commit()
        return {**_view(assessment), **graded_view, "outcome_note": out.note, "level_change": out.change}

    try:
        next_item = _next_question(db, assessment, assessment.skill.name)
    except Exception:
        db.rollback()  # the answer is not kept, so the user can simply send it again
        raise
    db.commit()
    return {**_view(assessment, next_item), **graded_view}


def _outcome_note(assessment: SkillAssessment) -> str | None:
    """Short outcome for history views (the full rule-based note is returned
    with the answer that completes the test)."""
    if assessment.status != "completed":
        return None
    lvl = assessment.assessed_level
    return f"Verified level after this test: {_cap(lvl) if lvl else 'not verified'}."


def _complete(db: Session, profile: Profile, assessment: SkillAssessment) -> Outcome:
    tested = assessment.current_difficulty
    params = irt.load_params()
    result = irt.score_attempt(attempt_responses(assessment.items), tested, params)
    ps_row = next((p for p in profile.skills or [] if p.skill_id == assessment.skill_id), None)
    skill = assessment.skill.name if assessment.skill else "this skill"
    current = ps_row.assessed_proficiency_level if ps_row is not None else assessment.verified_before
    failed = ps_row.failed_attempts_at_level if ps_row is not None else 0
    out = decide(current, failed or 0, tested, result, params, skill)
    now = datetime.now(timezone.utc)
    assessment.status = "completed"
    assessment.assessed_level = out.level
    assessment.score = round(result.correct / result.asked, 3) if result.asked else 0.0
    assessment.correct_count = result.correct
    assessment.question_count = result.asked
    assessment.pass_mark = PASS_MARK
    assessment.passed = result.passed
    assessment.proficiency_score = result.proficiency_score
    assessment.theta = None if result.method != "irt" else result.theta
    assessment.p_at_or_above = None if result.method != "irt" else result.p_at_or_above
    assessment.scoring_method = result.method
    assessment.completed_at = now
    if ps_row is not None:
        ps_row.assessed_proficiency_level = out.level
        ps_row.failed_attempts_at_level = out.failed_attempts
        # the latest result counts: its score and assessment are what the profile shows
        ps_row.verified_score = result.proficiency_score
        ps_row.verified_assessment_id = assessment.id
        ps_row.assessed_at = now
        ps_row.assessment_weaknesses = clean_weaknesses(assessment.weaknesses)
    return out


def abandon(db: Session, user_id: UUID, assessment_id: UUID) -> dict[str, Any]:
    profile = _profile(db, user_id)
    assessment = db.scalar(
        select(SkillAssessment)
        .where(SkillAssessment.id == assessment_id, SkillAssessment.profile_id == profile.id)
        .options(selectinload(SkillAssessment.items), selectinload(SkillAssessment.skill))
    )
    if assessment is None:
        raise AssessmentError("Assessment not found.", 404)
    if assessment.status == "in_progress":
        assessment.status = "abandoned"
        db.commit()
    return _view(assessment)


def history(db: Session, user_id: UUID, limit: int = 20) -> list[dict[str, Any]]:
    profile = _profile(db, user_id)
    rows = db.scalars(
        select(SkillAssessment)
        .where(SkillAssessment.profile_id == profile.id)
        .options(selectinload(SkillAssessment.items), selectinload(SkillAssessment.skill))
        .order_by(SkillAssessment.created_at.desc())
        .limit(limit)
    ).all()
    return [_view(a) for a in rows]

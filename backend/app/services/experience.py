"""Experience summary: professional vs internship vs projects, without double counting.

Rules
-----
* Work entries are intervals (start_date .. end_date | now). Overlapping
  entries are merged before summing, so two parallel jobs in 2023 count
  once.
* Internships (``employment_type == "internship"``, or a title such as
  "Intern"/"Trainee"/"Apprentice" when the type is unset) are counted
  separately; internship time that overlaps professional work is removed.
* ``effective_years`` = professional + 0.5 x internship: what the ranker's
  experience signals consume. Internships give partial credit; projects
  are counted but never converted into years.
* Technology-specific years come from the de-overlapped intervals of the
  entries that list the skill in ``skills_used``.
* Years are never converted into proficiency: proficiency comes only from
  the user (claimed) or a skill assessment (assessed).

Pure functions over the profile's JSONB ``work_experience`` (the source of
truth the structured ``experience`` rows are synced from), so no extra
queries on the ranking path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable

INTERNSHIP_WEIGHT = 0.5
EMPLOYMENT_TYPES = ("full_time", "part_time", "internship", "freelance")
_INTERN_TITLE = re.compile(r"\b(intern|internship|trainee|apprentice)\b", re.I)
_PRESENT = re.compile(r"^(present|current|now|till date|ongoing)$", re.I)
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


@dataclass
class ExperienceSummary:
    professional_years: float = 0.0
    internship_years: float = 0.0
    effective_years: float | None = None      # None = no dated entries (use the stated total)
    overlap_removed_years: float = 0.0
    project_count: int = 0
    dated_entries: int = 0
    per_skill_years: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "professional_years": self.professional_years,
            "internship_years": self.internship_years,
            "effective_years": self.effective_years,
            "overlap_removed_years": self.overlap_removed_years,
            "project_count": self.project_count,
            "dated_entries": self.dated_entries,
            "per_skill_years": self.per_skill_years,
        }


def parse_month(raw: Any, *, today: date | None = None) -> date | None:
    """'2021-06', '06/2021', 'Jun 2021', 'June, 2021', '2021', 'Present' -> first of month."""
    today = today or date.today()
    text = str(raw or "").strip()
    if not text:
        return None
    if _PRESENT.match(text):
        return date(today.year, today.month, 1)
    m = re.match(r"^(\d{4})[-/.](\d{1,2})", text)
    if m:
        return _safe(int(m.group(1)), int(m.group(2)))
    m = re.match(r"^(\d{1,2})[-/.](\d{4})$", text)
    if m:
        return _safe(int(m.group(2)), int(m.group(1)))
    m = re.match(r"^([A-Za-z]{3,9})[\s,.']*(\d{4})$", text)
    if m and m.group(1)[:3].lower() in _MONTHS:
        return _safe(int(m.group(2)), _MONTHS[m.group(1)[:3].lower()])
    m = re.match(r"^(\d{4})$", text)
    if m:
        return _safe(int(m.group(1)), 1)
    return None


def _safe(year: int, month: int) -> date | None:
    if 1950 <= year <= 2100 and 1 <= month <= 12:
        return date(year, month, 1)
    return None


def _months(d: date) -> int:
    return d.year * 12 + d.month


def is_internship(item: dict[str, Any]) -> bool:
    kind = str(item.get("employment_type") or "").lower().strip()
    if kind:
        return kind == "internship"
    return bool(_INTERN_TITLE.search(str(item.get("title") or "")))


def entry_interval(item: dict[str, Any], *, today: date | None = None) -> tuple[int, int] | None:
    """[start, end) in absolute months, end inclusive of the last month."""
    today = today or date.today()
    start = parse_month(item.get("start_date"), today=today)
    if start is None:
        return None
    if item.get("current") or not str(item.get("end_date") or "").strip():
        end = date(today.year, today.month, 1)
    else:
        end = parse_month(item.get("end_date"), today=today)
    if end is None or end < start:
        return None
    return _months(start), _months(end) + 1


def merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _total(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in intervals)


def _subtract(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Parts of merged `a` not covered by merged `b`."""
    out: list[tuple[int, int]] = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            out.append((cur, e))
    return out


def summarize(work_experience: list[dict[str, Any]] | None, *, project_count: int = 0,
              today: date | None = None) -> ExperienceSummary:
    pro: list[tuple[int, int]] = []
    intern: list[tuple[int, int]] = []
    by_skill: dict[str, list[tuple[int, int]]] = {}
    raw_months = 0
    dated = 0
    for item in work_experience or []:
        if not isinstance(item, dict):
            continue
        iv = entry_interval(item, today=today)
        if iv is None:
            continue
        dated += 1
        raw_months += iv[1] - iv[0]
        (intern if is_internship(item) else pro).append(iv)
        for name in item.get("skills_used") or []:
            key = str(name).lower().strip()
            if key:
                by_skill.setdefault(key, []).append(iv)

    pro_m = merge(pro)
    intern_only = _subtract(merge(intern), pro_m)
    pro_years = round(_total(pro_m) / 12.0, 2)
    intern_years = round(_total(intern_only) / 12.0, 2)
    counted = _total(pro_m) + _total(intern_only)
    return ExperienceSummary(
        professional_years=pro_years,
        internship_years=intern_years,
        effective_years=round(pro_years + INTERNSHIP_WEIGHT * intern_years, 2) if dated else None,
        overlap_removed_years=round(max(0, raw_months - counted) / 12.0, 2),
        project_count=project_count,
        dated_entries=dated,
        per_skill_years={k: round(_total(merge(v)) / 12.0, 2) for k, v in sorted(by_skill.items())},
    )


def summarize_profile(profile: Any, *, today: date | None = None) -> ExperienceSummary:
    projects = 0
    try:
        projects = len(getattr(profile, "project_rows", None) or [])
    except Exception:  # noqa: BLE001 - detached instance: projects are optional context
        projects = 0
    return summarize(getattr(profile, "work_experience", None), project_count=projects, today=today)


# ---------------------------------------------------------------------------
# Proficiency + experience gaps for one job (gap page, roadmap, Copilot)
# ---------------------------------------------------------------------------

_LEVEL_RANK = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}
# level a role of this seniority typically expects in its core skills
_EXPECTED_BY_JOB_LEVEL = {"entry": "beginner", "mid": "intermediate", "senior": "advanced",
                          "lead": "advanced", "executive": "advanced"}


def _val(level: Any) -> str | None:
    v = getattr(level, "value", level)
    return str(v).lower() if v else None


def proficiency_gaps(profile: Any, job_skill_names: list[str], job_level: Any) -> list[dict[str, Any]]:
    """Held job skills whose effective level (assessed, else claimed) is below
    what the job's seniority expects, plus skills where an assessment came in
    below the claim (over-claimed) — each with the assessment's weaknesses."""
    expected = _EXPECTED_BY_JOB_LEVEL.get(_val(job_level) or "mid", "intermediate")
    wanted = {n.lower().strip() for n in job_skill_names}
    out: list[dict[str, Any]] = []
    for ps in getattr(profile, "skills", None) or []:
        if ps.skill is None or ps.skill.name.lower().strip() not in wanted:
            continue
        claimed = _val(ps.proficiency_level)
        assessed = _val(getattr(ps, "assessed_proficiency_level", None))
        effective = assessed or claimed
        below = effective is not None and _LEVEL_RANK.get(effective, 0) < _LEVEL_RANK[expected]
        overclaimed = bool(assessed and claimed and _LEVEL_RANK.get(assessed, 0) < _LEVEL_RANK.get(claimed, 0))
        if below or overclaimed:
            out.append({
                "skill": ps.skill.name,
                "claimed": claimed,
                "assessed": assessed,
                "expected": expected,
                "verified": assessed is not None,
                "reason": "below the level this role expects" if below else "assessment came in below your claim",
                "weaknesses": list(getattr(ps, "assessment_weaknesses", None) or [])[:5],
            })
    return out


def experience_gap(profile: Any, job_level: Any) -> dict[str, Any]:
    from app.models.enums import ExperienceLevel  # noqa: PLC0415
    from app.services.scoring import EXPERIENCE_LEVEL_RANGES  # noqa: PLC0415

    summary = summarize_profile(profile)
    try:
        lo, _hi = EXPERIENCE_LEVEL_RANGES[ExperienceLevel(_val(job_level) or "mid")]
    except (ValueError, KeyError):
        lo = 0.0
    years = summary.effective_years if summary.effective_years is not None else (
        float(getattr(profile, "years_of_experience", None) or 0.0)
    )
    return {
        "required_min_years": lo,
        "effective_years": round(years, 2),
        "professional_years": summary.professional_years,
        "internship_years": summary.internship_years,
        "project_count": summary.project_count,
        "source": "work history (de-overlapped)" if summary.effective_years is not None else "stated total",
        "gap_years": round(max(0.0, lo - years), 2),
    }

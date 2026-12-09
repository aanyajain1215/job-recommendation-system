"""Criteria features — ONE implementation for training and serving.

The learned rankers (ml/train_criteria_ranker.py) and the live recommender
(app/services/ranking/) both call these functions, so every model input is
computed identically offline and online ("train == serve").

Features cover exactly the agreed ranking criteria:
* skills        — job skills found among the candidate's skills (required
                  weight 1, "nice to have" 0.5) and how many the job lists;
* education     — candidate's highest degree vs the degree the job asks for;
* experience    — candidate's professional years vs the years the job asks for;
* career stage  — years since (or until) graduation;
* job level     — supplied by the job-level classifier (component 2).
Location, salary and job type come from the conjoint model (component 3) and
the user's stated preferences, not from text.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache

# ---------------------------------------------------------------------------
# Degrees
# ---------------------------------------------------------------------------
# rank ladder (matches scoring.EDUCATION_RANKS semantics): 1 school, 2 diploma /
# associate, 3 bachelor, 4 master, 5 doctorate
_FIELD = r"(?:\s+(?:in|of)\s+[A-Z]|\s*\(|\s*[-,/]\s*(?:CS|CSE|IT|ECE|EE|ME|Computer|Information|Electronics|Mech))"
_DEGREE_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (5, re.compile(r"\b(?:ph\.?\s?d|doctorate|doctor of philosophy|d\.?phil)\b", re.I)),
    (4, re.compile(
        r"\bmaster'?s?\b(?!\s+(?:data|file|record|schedule|plan|key|copy|class))|\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bmba\b|"
        r"\bmca\b|\bm\.?\s?eng\b|\bpost\s?-?\s?graduat", re.I)),
    (4, re.compile(r"\bM\.S\.|\bM\.S(?=\s*[:|,])|\bM\.E\.|\bMS" + _FIELD + r"|\bME" + _FIELD)),
    (3, re.compile(
        r"\bbachelor'?s?\b|\bb\.?\s?tech\b|\bb\.?\s?sc\b|\bbca\b|\bb\.?\s?com\b|\bb\.?\s?eng\b|\bundergraduate degree\b|"
        r"\b4[\s-]year degree\b|\bcollege degree\b|\buniversity degree\b|\bgraduate degree in\b", re.I)),
    (3, re.compile(r"\bB\.S\.|\bB\.S(?=\s*[:|,])|\bB\.E\.|\bB\.A\.|\bBS" + _FIELD + r"|\bBE" + _FIELD + r"|\bBA" + _FIELD)),
    (2, re.compile(r"\bassociate'?s? degree\b|\bassociates? (?:of|in) (?:applied )?(?:arts|science)\b|\bdiploma\b|"
                   r"\bpolytechnic\b|\b2[\s-]year degree\b", re.I)),
    (2, re.compile(r"\bA\.?A\.?S?\.?(?=\s*[:|,])|\bA\.S\.(?=\s*[:|,])")),
    (1, re.compile(r"\bhigh school\b|\bhsc\b|\bssc\b|\b12\s?th\b|\bged\b|\bsecondary school\b|\bclass\s+(?:xii|12)\b|"
                   r"\bhigher secondary\b|\bsenior secondary\b", re.I)),
)
_DEGREE_NOT = re.compile(r"\bmaster\s?card\b|\bscrum master\b|\bmaster data\b|\bquiz master\b", re.I)
_PREFERRED = re.compile(r"\b(prefer(?:red|ably)?|a plus|nice to have|desirable|bonus|advantage|ideally)\b", re.I)
_EQUIVALENT = re.compile(r"\bor equivalent\b|\bequivalent (?:work )?experience\b|\bor related experience\b", re.I)


_GLUED = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")


def unglue(text: str) -> str:
    """Split words glued by PDF/HTML extraction ("totoBachelor", "Expected in2010")
    so word-boundary patterns can see them. Lengths change; callers that need
    offsets work on the unglued text throughout."""
    return _GLUED.sub(" ", text or "")


def _degree_mentions(text: str) -> list[tuple[int, int]]:
    """[(rank, char offset)] for every degree mention (text must already be unglued)."""
    clean = _DEGREE_NOT.sub(lambda m: " " * len(m.group(0)), text or "")
    hits: list[tuple[int, int]] = []
    for rank, pat in _DEGREE_PATTERNS:
        hits.extend((rank, m.start()) for m in pat.finditer(clean))
    return hits


def candidate_degree_rank(text: str) -> int | None:
    """Highest degree the candidate's text mentions (None = not stated)."""
    hits = _degree_mentions(unglue(text))
    return max((r for r, _ in hits), default=None)


def required_degree(text: str) -> tuple[int | None, bool]:
    """(minimum degree rank the job asks for, equivalent-experience accepted).

    A degree named only in a "preferred / a plus" sentence is not a
    requirement; when several are required ("Bachelor's or Master's") the
    lowest one is the bar.
    """
    t = unglue(text)
    required: list[int] = []
    for rank, pos in _degree_mentions(t):
        start = max(t.rfind(".", 0, pos), t.rfind("\n", 0, pos)) + 1
        end_candidates = [i for i in (t.find(".", pos), t.find("\n", pos)) if i != -1]
        sentence = t[start: min(end_candidates) if end_candidates else len(t)]
        if not _PREFERRED.search(sentence):
            required.append(rank)
    return (min(required) if required else None), bool(_EQUIVALENT.search(t))


# ---------------------------------------------------------------------------
# Years: graduation, professional experience, requirement
# ---------------------------------------------------------------------------
_YEAR = re.compile(r"(?<!\d)(19[6-9]\d|20[0-4]\d)(?!\d)")
_GRAD_CONTEXT = re.compile(
    r"graduat|degree|bachelor|master|b\.?tech|m\.?tech|b\.?sc|m\.?sc|b\.?e\.|m\.?s\.|university|college|institute|"
    r"class of|batch|expected|pursuing|gpa|cgpa",
    re.I,
)


EDUCATION_LEVELS = {1: "high_school", 2: "diploma", 3: "bachelor", 4: "master", 5: "doctorate"}
EDUCATION_RANK = {v: k for k, v in EDUCATION_LEVELS.items()}
_SECTION_EDU = re.compile(r"^\s*(?:education(?:al)?(?:\s+(?:and|&)\s+training)?|academic(?:s| background| qualifications?)?|"
                          r"qualifications?)\s*:?\s*$", re.I | re.M)
_SECTION_ANY = re.compile(r"^\s*(?:experience|work experience|employment|professional experience|skills|technical skills|"
                          r"projects?|certifications?|awards|achievements|summary|objective|interests|hobbies|languages|"
                          r"references|publications|activities|internships?)\s*:?\s*$", re.I | re.M)
_SP = r"[^\S\n]"  # whitespace without newlines
_INSTITUTION = re.compile(
    rf"((?:[A-Z][\w&.'-]*{_SP}+){{0,6}}(?:University|College|Institute|School|Academy|Polytechnic|IIT|NIT|IIIT|BITS)"
    rf"(?:{_SP}+(?:of|for){_SP}+(?:[A-Z][\w&.'-]*{_SP}?){{1,5}})?)"
)
_DEGREE_END = re.compile(r"\s*(?:[,|;:(]|\s[-–—]\s|\n|(?<!\d)(?:19|20)\d\d|\bExpected\b|\bGPA\b|\bCGPA\b)")
_FIELD_AFTER = re.compile(rf"^(?:{_SP}*(?:\(|in{_SP}+|[:,|-]|[-–—]){_SP}*)([A-Z][A-Za-z&/ ]{{2,60}}?)(?=\s*(?:[,|;(\n]|\s[-–—]\s|$|(?<!\d)(?:19|20)\d\d|Expected|GPA|CGPA))")


def _education_text(t: str) -> str:
    """The education section if the resume has one, else the whole text."""
    m = _SECTION_EDU.search(t)
    if not m:
        return t
    nxt = _SECTION_ANY.search(t, m.end())
    return t[m.end(): nxt.start() if nxt else len(t)]


def education_entries(text: str, *, reference_year: int | None = None) -> list[dict]:
    """Deterministic education rows: [{degree, level, rank, institution,
    field_of_study, year}], newest first. Shared by the resume parser and the
    ranker so both read the same degree and graduation year.

    Each degree mention owns the text up to the next mention (at most 220
    characters), so two degrees on one line keep their own year and school.
    """
    t = unglue(text)
    ref = reference_year or date.today().year
    sec = _education_text(t)
    mentions: list[tuple[int, int]] = []
    for rank, pos in sorted(_degree_mentions(sec), key=lambda h: h[1]):
        if mentions and pos - mentions[-1][1] < 40 and rank == mentions[-1][0]:
            continue  # "Bachelor of Technology (B.Tech)": one degree, two spellings
        mentions.append((rank, pos))
    rows: list[dict] = []
    seen: set[tuple[int, int | None]] = set()
    for i, (rank, pos) in enumerate(mentions):
        nxt = mentions[i + 1][1] if i + 1 < len(mentions) else len(sec)
        prev = mentions[i - 1][1] + 5 if i else 0
        fwd = sec[pos: min(nxt, pos + 220)]
        back = sec[max(prev, pos - 120): pos]
        years = [int(y) for y in _YEAR.findall(fwd) if int(y) <= ref + 6] or \
                [int(y) for y in _YEAR.findall(back.split("\n")[-1]) if int(y) <= ref + 6]
        year = max(years) if years else None
        if (rank, year) in seen:
            continue
        seen.add((rank, year))
        inst = _INSTITUTION.search(fwd) or _INSTITUTION.search(back.split("\n")[-1])
        end = _DEGREE_END.search(fwd, 2)
        degree = fwd[: end.start() if end else 60].strip(" ,:-\t")[:80]
        fld = _FIELD_AFTER.match(fwd[len(degree):]) if degree else None
        field = fld.group(1).strip() if fld else None
        if field and inst and field in inst.group(1):
            field = None
        if field is None and " in " in degree:  # "B.Tech in Computer Science"
            degree, field = (part.strip() for part in degree.split(" in ", 1))
        rows.append({
            "degree": degree or EDUCATION_LEVELS[rank].replace("_", " ").title(),
            "level": EDUCATION_LEVELS[rank], "rank": rank,
            "institution": inst.group(1).strip()[:150] if inst else None,
            "field_of_study": field[:100] if field else None,
            "year": year,
        })
    rows.sort(key=lambda r: (r["year"] or 0, r["rank"]), reverse=True)
    return rows


def graduation_year(text: str, *, reference_year: int | None = None) -> int | None:
    """Graduation year: the latest year of an extracted degree (highest level
    first among degrees); otherwise the latest year written near an education
    keyword. Expected years count; years > 6 after the reference are typos.
    """
    entries = [e for e in education_entries(text, reference_year=reference_year) if e["year"] and e["rank"] >= 2]
    if entries:
        return max(e["year"] for e in entries)
    t = unglue(text)
    ref = reference_year or date.today().year
    years: list[int] = []
    for m in _YEAR.finditer(t):
        y = int(m.group(1))
        if y > ref + 6:
            continue
        window = t[max(0, m.start() - 120): m.end() + 60]
        if _GRAD_CONTEXT.search(window):
            years.append(y)
    return max(years) if years else None


def reference_year_of(text: str) -> int | None:
    """Latest plausible year in a document (resume 'as of' year) — training
    data have no submission date, so 'years since graduation' is measured
    against the newest date the resume itself mentions."""
    ys = [int(y) for y in _YEAR.findall(text or "")]
    return max(ys) if ys else None


def professional_years_from_text(text: str) -> float | None:
    from app.services.resume_parser import _estimate_years  # date-span parser

    return _estimate_years(text or "")


def required_years(text: str) -> float | None:
    from app.services.ingest.parse import parse_years

    return parse_years(text or "")


def asks_for_freshers(text: str) -> bool:
    from app.services.ingest.parse import detect_fresher

    return detect_fresher(text or "")


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _surface_pairs() -> tuple[tuple[str, str], ...]:
    from app.services.ingest.structure import load_surface_pairs

    return tuple(load_surface_pairs())


def skills_in(text: str, title: str = "") -> dict[str, bool]:
    """{canonical skill (lower): is_required} found in a text."""
    from app.services.ingest.structure import extract_skills

    return {name.lower(): req for name, req in extract_skills(title, text or "", list(_surface_pairs()))}


def skill_coverage(job_skills: dict[str, bool], candidate_skills: set[str]) -> tuple[float | None, int, int]:
    """(weighted share of job skills the candidate has, matched, job skill count).

    Required skills weigh 1, "nice to have" 0.5.  None when the job lists no
    recognisable skills (the ranker then relies on the text-fit signal).
    """
    if not job_skills:
        return None, 0, 0
    total = sum(1.0 if req else 0.5 for req in job_skills.values())
    got = sum((1.0 if req else 0.5) for s, req in job_skills.items() if s in candidate_skills)
    matched = sum(1 for s in job_skills if s in candidate_skills)
    return got / total, matched, len(job_skills)


# ---------------------------------------------------------------------------
# Feature vector
# ---------------------------------------------------------------------------
@dataclass
class CriteriaFeatures:
    # skills
    skill_coverage: float          # 0..1 (0.5 imputed when the job lists no skills; see has_job_skills)
    has_job_skills: float          # 1 if the job lists recognisable skills
    job_skill_count_log: float     # log1p(number of job skills): reliability of coverage
    text_fit: float                # M0 cross-encoder probability (resume <-> job text)
    # education
    candidate_degree: float        # 0 unknown, else 1..5
    required_degree: float         # 0 none stated, else 1..5
    degree_gap: float              # candidate - required (0 when either unknown)
    degree_equivalent_ok: float    # job accepts equivalent experience
    # experience / career stage
    candidate_years: float         # professional years (0 when unknown, see flag)
    candidate_years_known: float
    required_years_: float         # years the job asks for (0 when not stated)
    required_years_known: float
    years_gap: float               # candidate - required (0 when either unknown)
    years_since_graduation: float  # negative = still studying; 0 when unknown
    graduation_known: float
    job_asks_freshers: float
    # job level (component 2): expected ordinal level 0..5 and P(internship/entry)
    job_level_expected: float
    job_level_junior_prob: float

    def vector(self) -> list[float]:
        return list(asdict(self).values())

    @classmethod
    def names(cls) -> list[str]:
        return list(cls.__dataclass_fields__)


def build(
    *,
    candidate_text: str,
    candidate_skills: set[str],
    job_title: str,
    job_text: str,
    text_fit: float,
    job_level_probs: list[float] | None,
    candidate_years: float | None = None,
    graduation: int | None = None,
    candidate_degree: int | None = None,
    reference_year: int | None = None,
) -> CriteriaFeatures:
    """Feature vector for one (candidate, job) pair.

    Structured profile values (years from dated work history, graduation year
    and degree from the education table) override text extraction when given.
    """
    import math

    job_sk = skills_in(job_text, job_title)
    cov, _matched, n_job = skill_coverage(job_sk, candidate_skills)
    deg_c = candidate_degree if candidate_degree is not None else candidate_degree_rank(candidate_text)
    deg_r, eq_ok = required_degree(job_text)
    yrs_c = candidate_years if candidate_years is not None else professional_years_from_text(candidate_text)
    yrs_r = required_years(job_text)
    ref = reference_year or date.today().year
    grad = graduation if graduation is not None else graduation_year(candidate_text, reference_year=ref)
    if job_level_probs:
        expected = float(sum(i * p for i, p in enumerate(job_level_probs)))
        junior = float(job_level_probs[0] + job_level_probs[1])
    else:
        expected, junior = 2.5, 0.5
    return CriteriaFeatures(
        skill_coverage=cov if cov is not None else 0.5,
        has_job_skills=1.0 if cov is not None else 0.0,
        job_skill_count_log=math.log1p(n_job),
        text_fit=float(text_fit),
        candidate_degree=float(deg_c or 0),
        required_degree=float(deg_r or 0),
        degree_gap=float((deg_c - deg_r) if (deg_c and deg_r) else 0),
        degree_equivalent_ok=1.0 if eq_ok else 0.0,
        candidate_years=float(yrs_c or 0.0),
        candidate_years_known=1.0 if yrs_c is not None else 0.0,
        required_years_=float(yrs_r or 0.0),
        required_years_known=1.0 if yrs_r is not None else 0.0,
        years_gap=float((yrs_c - yrs_r) if (yrs_c is not None and yrs_r is not None) else 0.0),
        years_since_graduation=float(ref - grad) if grad else 0.0,
        graduation_known=1.0 if grad else 0.0,
        job_asks_freshers=1.0 if asks_for_freshers(job_text) else 0.0,
        job_level_expected=expected,
        job_level_junior_prob=junior,
    )


# ---------------------------------------------------------------------------
# Career stage (display + explanations; the ranker uses the raw features)
# ---------------------------------------------------------------------------
def career_stage(graduation: int | None, professional_years: float | None, *, today: date | None = None) -> str:
    """student_final | student_early | fresher | experienced | unknown."""
    today = today or date.today()
    yrs = professional_years or 0.0
    if graduation is not None:
        if graduation > today.year:
            return "student_final" if graduation - today.year <= 1 else "student_early"
        if today.year - graduation <= 1 and yrs < 1.0:
            return "fresher"
        return "experienced" if yrs >= 1.0 or today.year - graduation > 1 else "fresher"
    if professional_years is None:
        return "unknown"
    return "experienced" if yrs >= 1.0 else "fresher"

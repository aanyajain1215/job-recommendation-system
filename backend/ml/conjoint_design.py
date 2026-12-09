"""Choice-based conjoint (CBC) study design — component 3 of the ranking overhaul.

Two blocks, answered by different respondent groups (the form branches on role):

* Part A (job seekers): which of two jobs they would apply to, or neither.
  Attributes are the seeker PREFERENCES the public resume–JD data cannot teach:
  location, work arrangement, salary relative to the respondent's own
  expectation, employment type.  Fit (skills/education/experience) is learned
  by the neural ranker instead, so nothing is counted twice.
* Part B (recruiters, interviewers, placement staff): which of two applicants
  they would shortlist for a stated role, or neither.  Attributes describe the
  platform's skill evidence (verified / experience-based / not set / missing,
  relative to the employer's required level), assessment performance and
  career stage.  Their part-worths become the native-job suitability model.

Levels are defined RELATIVE to the respondent's own situation ("your
preferred city", "+20% over your expectation") so the estimated part-worths
transfer to any app user whose preferences are on their profile.

Designs are D-efficient for a multinomial logit with zero priors (standard
when no pilot exists), built by a seeded coordinate-exchange search, split
into blocks (survey versions) with level balance checked.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "conjoint"

N_VERSIONS = 6            # survey versions (separate pre-filled links)
TASKS_A = 12              # random-design tasks per seeker
TASKS_B = 10              # random-design tasks per recruiter


@dataclass(frozen=True)
class Attribute:
    key: str
    question_label: str
    levels: tuple[str, ...]
    level_labels: tuple[str, ...]
    # levels given no column of their own: implied by another attribute
    # (e.g. "no test taken" <=> the main skill is unverified) — coding them
    # would make the design matrix exactly collinear.
    uncoded: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Part A — job seekers
# ---------------------------------------------------------------------------
PART_A: tuple[Attribute, ...] = (
    Attribute(
        "location", "Location",
        ("preferred_city", "same_state", "other_state"),
        ("Your preferred city", "Another city in the same state", "A city in another state"),
    ),
    Attribute(
        "work_mode", "Work arrangement",
        ("onsite", "hybrid", "remote"),
        ("Onsite (5 days in office)", "Hybrid (2-3 office days)", "Fully remote"),
    ),
    Attribute(
        "salary", "Salary compared with what you expect",
        ("minus20", "match", "plus20", "plus40"),
        ("20% below your expectation", "Matches your expectation", "20% above your expectation",
         "40% above your expectation"),
    ),
    Attribute(
        "employment_type", "Employment type",
        ("full_time", "internship", "contract"),
        ("Full-time (permanent)", "Internship (6 months, may convert to full-time)", "Contract (12 months)"),
    ),
)

# Numeric value of each salary level (log of the ratio to the expectation) —
# lets the model test a log-linear salary utility against free part-worths.
SALARY_LOG_RATIO = {"minus20": float(np.log(0.8)), "match": 0.0,
                    "plus20": float(np.log(1.2)), "plus40": float(np.log(1.4))}

# ---------------------------------------------------------------------------
# Part B — recruiters / placement staff
# ---------------------------------------------------------------------------
EVIDENCE_LEVELS = (
    "verified_above", "verified_at", "verified_below",
    "exp_at", "exp_below", "not_set", "missing",
)
EVIDENCE_LABELS = (
    "Verified by test: one level ABOVE the required level",
    "Verified by test: AT the required level",
    "Verified by test: one level BELOW the required level",
    "Not tested; experience suggests the required level",
    "Not tested; experience suggests one level below",
    "Listed on profile; no experience given, not tested",
    "Skill not on profile",
)
PART_B: tuple[Attribute, ...] = (
    Attribute("primary_skill", "Main REQUIRED skill", EVIDENCE_LEVELS, EVIDENCE_LABELS),
    Attribute(
        "secondary_skill", "NICE-TO-HAVE skill",
        ("verified_at_or_above", "unverified", "missing"),
        ("Verified by test at or above the wanted level", "On profile, not tested", "Not on profile"),
    ),
    Attribute(
        "test_performance", "Score on the main skill's test",
        ("high", "moderate", "none"),
        ("High (7-8 of 8 correct)", "Moderate (5-6 of 8 correct)", "No test taken"),
        uncoded=("none",),
    ),
    Attribute(
        "stage", "Career stage",
        ("final_year_student", "fresher", "exp_1_2", "exp_3_5"),
        ("Final-year student (graduates next year)", "Recent graduate, no full-time work yet",
         "1-2 years of full-time experience", "3-5 years of full-time experience"),
    ),
)
ROLE_CONTEXTS = ("internship", "entry", "mid")
ROLE_CONTEXT_LABELS = {
    "internship": "Software engineering INTERN (6 months)",
    "entry": "ENTRY-LEVEL software engineer (0-1 years required)",
    "mid": "MID-LEVEL software engineer (2-5 years required)",
}

_VERIFIED = {"verified_above", "verified_at", "verified_below"}


def valid_b_profile(profile: dict[str, str]) -> bool:
    """Prohibitions: a test score exists only for a verified main skill."""
    verified = profile["primary_skill"] in _VERIFIED
    return (profile["test_performance"] != "none") == verified


# ---------------------------------------------------------------------------
# Coding + D-efficiency
# ---------------------------------------------------------------------------
def effects_code(attrs: tuple[Attribute, ...], profile: dict[str, str]) -> np.ndarray:
    """Dummy coding (first level = reference) — the parameterisation the
    estimators use, so the design is optimised for the model actually fit."""
    parts: list[float] = []
    for a in attrs:
        idx = a.levels.index(profile[a.key])
        parts.extend(
            1.0 if idx == j else 0.0
            for j in range(1, len(a.levels))
            if a.levels[j] not in a.uncoded
        )
    return np.asarray(parts)


def _d_error(tasks: list[list[dict]], attrs: tuple[Attribute, ...]) -> float:
    """D-error of an MNL design with zero priors (lower is better).

    With beta = 0 each alternative has prob 1/J, so the information matrix is
    sum_t X_t' (I/J - 11'/J^2) X_t.
    """
    k = len(effects_code(attrs, tasks[0][0]))
    info = np.zeros((k, k))
    for task in tasks:
        x = np.stack([effects_code(attrs, alt) for alt in task])
        j = len(task)
        center = x - x.mean(axis=0, keepdims=True)
        info += center.T @ center / j
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0:
        return float("inf")
    return float(np.exp(-logdet / k))


def _random_profile(attrs, rng, validator=None) -> dict[str, str]:
    while True:
        p = {a.key: rng.choice(a.levels) for a in attrs}
        if validator is None or validator(p):
            return p


def build_design(
    attrs: tuple[Attribute, ...],
    n_tasks_total: int,
    *,
    seed: int,
    validator=None,
    iterations: int = 4,
) -> list[list[dict]]:
    """Coordinate-exchange D-efficient design of 2-alternative tasks.

    Starts from a random valid design, then sweeps every (task, alternative,
    attribute) cell trying each level and keeps the change that lowers
    D-error.  Identical alternatives within a task are rejected (no
    information).  Deterministic for a seed.
    """
    rng = random.Random(seed)
    tasks = [[_random_profile(attrs, rng, validator) for _ in range(2)] for _ in range(n_tasks_total)]
    best = _d_error(tasks, attrs)
    for _ in range(iterations):
        improved = False
        for t, alt, a in itertools.product(range(n_tasks_total), range(2), attrs):
            current = tasks[t][alt][a.key]
            for level in a.levels:
                if level == current:
                    continue
                tasks[t][alt][a.key] = level
                ok = (validator is None or validator(tasks[t][alt])) and tasks[t][0] != tasks[t][1]
                err = _d_error(tasks, attrs) if ok else float("inf")
                if err < best - 1e-12:
                    best, current, improved = err, level, True
                else:
                    tasks[t][alt][a.key] = current
        if not improved:
            break
    return tasks


def level_balance(tasks: list[list[dict]], attrs: tuple[Attribute, ...]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for a in attrs:
        counts = {lvl: 0 for lvl in a.levels}
        for task in tasks:
            for alt in task:
                counts[alt[a.key]] += 1
        out[a.key] = counts
    return out


# Fixed tasks shown to every respondent (identical across versions): used as
# HOLDOUT tasks for out-of-sample validation (hit rate), never for fitting.
HOLDOUT_A = [
    [
        {"location": "preferred_city", "work_mode": "onsite", "salary": "match", "employment_type": "full_time"},
        {"location": "other_state", "work_mode": "remote", "salary": "plus20", "employment_type": "contract"},
    ],
    [
        {"location": "same_state", "work_mode": "hybrid", "salary": "minus20", "employment_type": "internship"},
        {"location": "other_state", "work_mode": "onsite", "salary": "plus40", "employment_type": "full_time"},
    ],
]
HOLDOUT_B = [
    ("entry", [
        {"primary_skill": "verified_at", "secondary_skill": "missing", "test_performance": "moderate", "stage": "fresher"},
        {"primary_skill": "exp_at", "secondary_skill": "verified_at_or_above", "test_performance": "none", "stage": "exp_1_2"},
    ]),
    ("mid", [
        {"primary_skill": "verified_above", "secondary_skill": "unverified", "test_performance": "high", "stage": "final_year_student"},
        {"primary_skill": "exp_below", "secondary_skill": "unverified", "test_performance": "none", "stage": "exp_3_5"},
    ]),
]
# Attention check (instructed response): the question text tells the
# respondent which option to pick.
ATTENTION_A = {"after_task": 6, "instruction": "To show you are reading carefully, please select \"Job B\" for this question.", "correct": "Job B"}
ATTENTION_B = {"after_task": 5, "instruction": "Quality check: please select \"Candidate A\" for this question.", "correct": "Candidate A"}
# Test-retest: random task 3 is shown again as the last task with A/B swapped.
REPEAT_A = {"source_task": 3, "position": TASKS_A + 1}
REPEAT_B = {"source_task": 2, "position": TASKS_B + 1}


def make_designs(seed: int = 20261208) -> dict:
    """All versions for both parts (random tasks + context for part B)."""
    a_tasks = build_design(PART_A, N_VERSIONS * TASKS_A, seed=seed)
    b_tasks = build_design(PART_B, N_VERSIONS * TASKS_B, seed=seed + 1, validator=valid_b_profile)
    rng = random.Random(seed + 2)
    # Randomise left/right position: the exchange search is blind to order,
    # so without this the stronger profile can sit in one slot more often and
    # be confounded with position (left-option) bias.
    for task in a_tasks + b_tasks:
        if rng.random() < 0.5:
            task.reverse()
    # role context per part-B task: balanced across the whole design
    contexts = [ROLE_CONTEXTS[i % len(ROLE_CONTEXTS)] for i in range(len(b_tasks))]
    rng.shuffle(contexts)
    versions = []
    for v in range(N_VERSIONS):
        versions.append({
            "version": f"V{v + 1}",
            "part_a": a_tasks[v * TASKS_A:(v + 1) * TASKS_A],
            "part_b": [
                {"context": contexts[v * TASKS_B + i], "alts": b_tasks[v * TASKS_B + i]}
                for i in range(TASKS_B)
            ],
        })
    return {
        "seed": seed,
        "versions": versions,
        "d_error": {"part_a": _d_error(a_tasks, PART_A), "part_b": _d_error(b_tasks, PART_B)},
        "level_balance": {"part_a": level_balance(a_tasks, PART_A), "part_b": level_balance(b_tasks, PART_B)},
    }


def write_design_files(design: dict) -> dict[str, Path]:
    """Long design tables (version, task, alt, attributes) for analysis."""
    import csv

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pa = DATA_DIR / "design_part_a.csv"
    pb = DATA_DIR / "design_part_b.csv"
    with pa.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["version", "task", "kind", "alt", *[a.key for a in PART_A]])
        for v in design["versions"]:
            for t, task in enumerate(v["part_a"], start=1):
                for alt_i, alt in enumerate(task):
                    w.writerow([v["version"], t, "random", "AB"[alt_i], *[alt[a.key] for a in PART_A]])
            for h, task in enumerate(HOLDOUT_A, start=1):
                for alt_i, alt in enumerate(task):
                    w.writerow([v["version"], f"H{h}", "holdout", "AB"[alt_i], *[alt[a.key] for a in PART_A]])
            src = v["part_a"][REPEAT_A["source_task"] - 1]
            for alt_i, alt in enumerate(reversed(src)):  # swapped positions
                w.writerow([v["version"], "R", "repeat", "AB"[alt_i], *[alt[a.key] for a in PART_A]])
    with pb.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["version", "task", "kind", "context", "alt", *[a.key for a in PART_B]])
        for v in design["versions"]:
            for t, task in enumerate(v["part_b"], start=1):
                for alt_i, alt in enumerate(task["alts"]):
                    w.writerow([v["version"], t, "random", task["context"], "AB"[alt_i], *[alt[a.key] for a in PART_B]])
            for h, (ctx, task) in enumerate(HOLDOUT_B, start=1):
                for alt_i, alt in enumerate(task):
                    w.writerow([v["version"], f"H{h}", "holdout", ctx, "AB"[alt_i], *[alt[a.key] for a in PART_B]])
            src = v["part_b"][REPEAT_B["source_task"] - 1]
            for alt_i, alt in enumerate(reversed(src["alts"])):
                w.writerow([v["version"], "R", "repeat", src["context"], "AB"[alt_i], *[alt[a.key] for a in PART_B]])
    return {"part_a": pa, "part_b": pb}


def _alt_block(attrs, alt: dict, name: str) -> list[str]:
    lines = [f"  **{name}**"]
    for a in attrs:
        lines.append(f"  - {a.question_label}: {a.level_labels[a.levels.index(alt[a.key])]}")
    return lines


def write_questionnaire(design: dict) -> Path:
    """The Google Form, section by section, for one version (V1 shown in full;
    the other versions differ only in the task profiles, listed in the design CSVs)."""
    v = design["versions"][0]
    L: list[str] = []
    L += [
        "# Job & Candidate Preference Survey (Google Form specification)",
        "",
        "> Choice-based conjoint questionnaire for the job-recommendation project (component 3).",
        "> Six versions (V1-V6) differ only in the job/candidate profiles shown; each version has its",
        "> own pre-filled link (`entry.version=V1` ... `V6`). The form branches on question 1.",
        "> Profiles for every version are in `design_part_a.csv` / `design_part_b.csv`.",
        "",
        "## Section 1 — Consent",
        "This anonymous survey (about 8 minutes) asks you to choose between job offers or job",
        "applicants. No name or email is collected. Answers are used only for a college project.",
        "- **I agree to take part** *(required checkbox)*",
        "",
        "## Section 2 — About you",
        "1. **Which of these best describes you?** *(required, single choice; branches)*",
        "   - Final-year student (B.Tech/BE or similar) → Section 3",
        "   - Student in an earlier year → Section 3",
        "   - Recent graduate (graduated in the last 12 months) → Section 3",
        "   - Working professional (1+ years) → Section 3",
        "   - Recruiter / HR → Section 5",
        "   - Technical interviewer / hiring manager → Section 5",
        "   - Faculty / placement officer → Section 5",
        "   - Other: ______ → Section 3",
        "2. **Survey version** *(pre-filled from your link; please do not change)*: V1-V6",
        "",
        "## Section 3 — Your situation (job seekers)",
        "3. Degree programme: B.Tech/BE · BCA · B.Sc · M.Tech/ME · MCA · Other: ____",
        "4. Branch / specialisation *(short answer, optional)*",
        "5. Year you graduate / graduated *(dropdown: 2024-2030)*",
        "6. Preferred city for your next job *(short answer)*",
        "7. Salary you expect in your next job, in ₹ lakh per annum *(short answer, e.g. 6-8)*",
        "8. Would you consider a fully remote job? Yes · No · Maybe",
        "",
        "## Section 4 — Choose a job (job seekers)",
        "Each question shows two job offers that are identical in everything not listed (same",
        "role, same company size, same skills fit). Pick the one you would apply to, or Neither.",
        "Answer options for every task: **Job A · Job B · Neither — I would not apply to either**",
        "",
    ]
    n = 0
    for t, task in enumerate(v["part_a"], start=1):
        n += 1
        L.append(f"**A{n}. Which job would you apply to?** *(required)*")
        L += _alt_block(PART_A, task[0], "Job A") + _alt_block(PART_A, task[1], "Job B") + [""]
        if t == ATTENTION_A["after_task"]:
            L += [f"**A-check.** {ATTENTION_A['instruction']} *(required)* — Job A · Job B · Neither", ""]
    for h, task in enumerate(HOLDOUT_A, start=1):
        L.append(f"**A-H{h}. Which job would you apply to?** *(required; same for all versions)*")
        L += _alt_block(PART_A, task[0], "Job A") + _alt_block(PART_A, task[1], "Job B") + [""]
    src = v["part_a"][REPEAT_A["source_task"] - 1]
    L.append("**A-last. Which job would you apply to?** *(required)*")
    L += _alt_block(PART_A, src[1], "Job A") + _alt_block(PART_A, src[0], "Job B") + [""]
    L += [
        "9. Anything else that matters to you when choosing a job? *(paragraph, optional)*",
        "→ Submit",
        "",
        "## Section 5 — Your hiring background (recruiters / interviewers / placement staff)",
        "10. Years involved in hiring or placements: 0-2 · 3-5 · 6-10 · More than 10",
        "11. Organisation type: Startup · Mid-size IT services · Product company · Large MNC ·",
        "    College placement cell · Other: ____",
        "",
        "## Section 6 — Choose a candidate",
        "The platform lets candidates verify skills with an 8-question test at a chosen level",
        "(Beginner / Intermediate / Advanced / Expert). Employers set a required level per skill.",
        "Each question states the role; the two applicants are identical in everything not listed.",
        "Answer options for every task: **Candidate A · Candidate B · Neither — I would not shortlist either**",
        "",
    ]
    for t, task in enumerate(v["part_b"], start=1):
        L.append(f"**B{t}. Role: {ROLE_CONTEXT_LABELS[task['context']]}. Whom would you shortlist?** *(required)*")
        L += _alt_block(PART_B, task["alts"][0], "Candidate A") + _alt_block(PART_B, task["alts"][1], "Candidate B") + [""]
        if t == ATTENTION_B["after_task"]:
            L += [f"**B-check.** {ATTENTION_B['instruction']} *(required)* — Candidate A · Candidate B · Neither", ""]
    for h, (ctx, task) in enumerate(HOLDOUT_B, start=1):
        L.append(f"**B-H{h}. Role: {ROLE_CONTEXT_LABELS[ctx]}. Whom would you shortlist?** *(required; same for all versions)*")
        L += _alt_block(PART_B, task[0], "Candidate A") + _alt_block(PART_B, task[1], "Candidate B") + [""]
    src = v["part_b"][REPEAT_B["source_task"] - 1]
    L.append(f"**B-last. Role: {ROLE_CONTEXT_LABELS[src['context']]}. Whom would you shortlist?** *(required)*")
    L += _alt_block(PART_B, src["alts"][1], "Candidate A") + _alt_block(PART_B, src["alts"][0], "Candidate B") + [""]
    L += [
        "12. Anything else you look for when shortlisting? *(paragraph, optional)*",
        "→ Submit",
        "",
        "## Design notes",
        f"- D-error (MNL, zero priors): part A {design['d_error']['part_a']:.4f}, part B {design['d_error']['part_b']:.4f}.",
        "- Quality controls: one instructed-response attention check per part; one repeated task",
        "  (A/B swapped) for test-retest consistency; two fixed holdout tasks per part for",
        "  out-of-sample validation. Holdout, check and repeat tasks are never used for fitting.",
    ]
    path = DATA_DIR / "questionnaire.md"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    d = make_designs()
    files = write_design_files(d)
    q = write_questionnaire(d)
    (DATA_DIR / "design_summary.json").write_text(
        json.dumps({"seed": d["seed"], "d_error": d["d_error"], "level_balance": d["level_balance"]}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(d["d_error"]), files, q)

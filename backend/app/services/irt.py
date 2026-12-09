"""Item Response Theory scoring for MCQ skill tests (component 4) and
Bayesian fusion with the experience prior (component 5).

Shared by the trainer (ml/train_irt.py) and the live service, so a test is
scored identically offline and online.

Measurement model (explanatory 3PL with known guessing)
------------------------------------------------------
Questions are written fresh by the LLM for every attempt, so no single item is
answered twice and per-item parameters cannot be estimated. Instead the
difficulty of a question is explained by its design facets (an LLTM-style
"explanatory" IRT, De Boeck & Wilson 2004):

    P(correct | theta) = c + (1 - c) * sigmoid(a_type * (theta - b_level - g_type))

* c = 1 / number of options (4-option MCQ: blind guessing is right 25% of the
  time). This comes from the test format, not from tuning.
* b_level: difficulty of each designed level (ordered by construction);
* g_type: extra difficulty of a question type (basics / output / tricky /
  scenario), sum-to-zero;
* a_type: how sharply a question type separates weaker from stronger people.
b, g and a are estimated from real answers by ml/train_irt.py (marginal
maximum a posteriori, Gauss-Hermite quadrature over theta ~ N(0, 1)).

What the numbers mean
---------------------
* Level threshold tau_L: the ability at which a person is expected to get the
  test's pass mark (5 of 8) right on level-L questions. "Verified at level L"
  means theta >= tau_L.
* Proficiency score (0-100): expected % correct on a reference test with one
  question of every level x type. It is a single scale across levels, so 70 at
  intermediate and 70 at advanced mean the same ability.
* A single attempt is judged on its own answers with a flat prior, so a test
  result never depends on the person's stated experience. The ranker uses the
  fused posterior: experience prior x likelihood of every answer given.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LEVELS: tuple[str, ...] = ("beginner", "intermediate", "advanced", "expert")
TYPES: tuple[str, ...] = ("basics", "output", "tricky", "scenario")
N_OPTIONS = 4
GUESS = 1.0 / N_OPTIONS
QUESTIONS_PER_TEST = 8
PASS_MARK = 5                      # correct answers needed: 5 of 8 (62.5%)
GRID = np.linspace(-6.0, 6.0, 481)  # theta grid for posteriors
FLAT_PRIOR_SD = 3.0                # "neutral" prior for judging one attempt

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "ml" / "artifacts"


@dataclass(frozen=True)
class Response:
    level: int        # 1..4 (beginner..expert), the level the question was written for
    qtype: str        # one of TYPES
    correct: bool


@dataclass
class IrtParams:
    b_level: list[float]                 # len 4, ordered
    g_type: dict[str, float]             # sum-to-zero
    a_type: dict[str, float]             # > 0
    version: str = "irt_params"
    provisional_levels: list[int] = field(default_factory=list)  # levels with no observed answers

    def difficulty(self, level: int, qtype: str) -> float:
        return self.b_level[level - 1] + self.g_type.get(qtype, 0.0)

    def discrimination(self, qtype: str) -> float:
        return self.a_type.get(qtype, float(np.mean(list(self.a_type.values()))))

    @classmethod
    def from_json(cls, data: dict) -> "IrtParams":
        return cls(b_level=list(data["b_level"]), g_type=dict(data["g_type"]), a_type=dict(data["a_type"]),
                   version=data.get("version", "irt_params"), provisional_levels=list(data.get("provisional_levels", [])))


@lru_cache(maxsize=4)
def load_params(name: str = "irt_params_v1") -> IrtParams | None:
    path = ARTIFACT_DIR / f"{name}.json"
    if not path.exists():
        return None
    return IrtParams.from_json(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# core probabilities
# ---------------------------------------------------------------------------
def p_correct(theta: np.ndarray | float, level: int, qtype: str, params: IrtParams) -> np.ndarray:
    a = params.discrimination(qtype)
    z = a * (np.asarray(theta, dtype=float) - params.difficulty(level, qtype))
    return GUESS + (1.0 - GUESS) / (1.0 + np.exp(-z))


def log_likelihood(responses: Iterable[Response], params: IrtParams, grid: np.ndarray = GRID) -> np.ndarray:
    ll = np.zeros_like(grid)
    for r in responses:
        p = p_correct(grid, r.level, r.qtype, params)
        ll += np.log(p if r.correct else 1.0 - p)
    return ll


def _normalise(logpost: np.ndarray) -> np.ndarray:
    w = np.exp(logpost - logpost.max())
    return w / w.sum()


def _normal_logpdf(x: np.ndarray, sd: float = 1.0) -> np.ndarray:
    return -0.5 * (x / sd) ** 2


# ---------------------------------------------------------------------------
# derived scales
# ---------------------------------------------------------------------------
def expected_fraction(theta: np.ndarray | float, level: int, params: IrtParams) -> np.ndarray:
    """Expected share correct on a level-L test (question types equally mixed)."""
    return np.mean([p_correct(theta, level, t, params) for t in TYPES], axis=0)


@lru_cache(maxsize=8)
def _thresholds_cached(key: str) -> tuple[float, ...]:
    params = IrtParams.from_json(json.loads(key))
    target = PASS_MARK / QUESTIONS_PER_TEST
    out = []
    for lvl in range(1, len(LEVELS) + 1):
        lo, hi = -10.0, 10.0
        for _ in range(80):  # expected_fraction is increasing in theta: bisection
            mid = 0.5 * (lo + hi)
            if float(expected_fraction(mid, lvl, params)) < target:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return tuple(out)


def thresholds(params: IrtParams) -> list[float]:
    key = json.dumps({"b_level": params.b_level, "g_type": params.g_type, "a_type": params.a_type}, sort_keys=True)
    return list(_thresholds_cached(key))


def reference_score(theta: np.ndarray | float, params: IrtParams) -> np.ndarray:
    """0-100: expected % correct on a reference test of every level x type."""
    return 100.0 * np.mean([expected_fraction(theta, lvl, params) for lvl in range(1, len(LEVELS) + 1)], axis=0)


def level_probabilities(weights: np.ndarray, params: IrtParams, grid: np.ndarray = GRID) -> list[float]:
    """P(level) under a posterior on the grid. 'beginner' covers everything below
    the intermediate threshold (including below the beginner pass mark)."""
    tau = thresholds(params)
    edges = [-np.inf, tau[1], tau[2], tau[3], np.inf]
    return [float(weights[(grid >= edges[k]) & (grid < edges[k + 1])].sum()) for k in range(len(LEVELS))]


# ---------------------------------------------------------------------------
# one attempt (verification) and the fused evidence (ranking)
# ---------------------------------------------------------------------------
@dataclass
class AttemptResult:
    tested_level: int
    correct: int
    asked: int
    passed: bool
    p_at_or_above: float         # P(theta >= tau_tested | this attempt's answers)
    theta: float                 # MAP ability from this attempt alone (near-flat prior)
    proficiency_score: float     # 0-100 reference scale
    method: str                  # "irt" or "pass_mark" (no fitted parameters yet)


def score_attempt(responses: Sequence[Response], tested_level: int, params: IrtParams | None = None) -> AttemptResult:
    """Judge ONE attempt on its own answers.

    Verified at the tested level when the most likely ability given these
    answers (MAP under a near-flat prior) reaches that level's threshold.
    The posterior mean is not used for the decision: with a guessing floor the
    likelihood has a long left tail, which would pull an exact pass-mark
    performance below the standard. P(theta >= tau) is reported as the
    confidence of the decision. Without fitted parameters the test's own
    pass mark (5 of 8) decides.
    """
    correct = sum(1 for r in responses if r.correct)
    asked = len(responses)
    if params is None:
        frac = correct / asked if asked else 0.0
        return AttemptResult(tested_level, correct, asked, correct >= _scaled_pass_mark(asked), float("nan"), float("nan"),
                             round(100.0 * frac, 1), "pass_mark")
    w = _normalise(log_likelihood(responses, params) + _normal_logpdf(GRID, FLAT_PRIOR_SD))
    tau = thresholds(params)[tested_level - 1]
    p_above = float(w[GRID >= tau].sum())
    theta_map = float(GRID[int(np.argmax(w))])
    score = float(reference_score(theta_map, params))
    return AttemptResult(tested_level, correct, asked, theta_map >= tau, round(p_above, 4), round(theta_map, 4),
                         round(score, 1), "irt")


def _scaled_pass_mark(asked: int) -> int:
    return math.ceil(PASS_MARK / QUESTIONS_PER_TEST * asked - 1e-9) if asked else PASS_MARK


def experience_theta_prior(level_prior: Sequence[float], params: IrtParams, grid: np.ndarray = GRID) -> np.ndarray:
    """Log-density on the grid: population N(0,1) split into level intervals,
    each interval reweighted by the experience prior P(level | months)."""
    tau = thresholds(params)
    edges = [-np.inf, tau[1], tau[2], tau[3], np.inf]
    base = np.exp(_normal_logpdf(grid))
    base /= base.sum()
    dens = np.zeros_like(grid)
    for k, pk in enumerate(level_prior):
        mask = (grid >= edges[k]) & (grid < edges[k + 1])
        mass = base[mask].sum()
        if mass > 0 and pk > 0:
            dens[mask] += pk * base[mask] / mass
    return np.log(np.maximum(dens, 1e-300))


@dataclass
class FusedEvidence:
    level_probs: list[float]     # P(beginner..expert | experience, all answers)
    theta: float
    proficiency_score: float
    p_at_least: list[float]      # P(level >= L) for L = beginner..expert


def fuse(level_prior: Sequence[float], responses: Sequence[Response], params: IrtParams) -> FusedEvidence:
    logpost = experience_theta_prior(level_prior, params) + log_likelihood(responses, params)
    w = _normalise(logpost)
    probs = level_probabilities(w, params)
    tail = [float(sum(probs[k:])) for k in range(len(LEVELS))]
    return FusedEvidence(
        level_probs=[round(p, 4) for p in probs],
        theta=round(float((w * GRID).sum()), 4),
        proficiency_score=round(float((w * reference_score(GRID, params)).sum()), 1),
        p_at_least=[round(t, 4) for t in tail],
    )

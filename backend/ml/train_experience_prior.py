"""Component 5 (part 1) — experience -> proficiency prior, learned from postings.

Question answered: "given N years of experience with a skill, how likely is
each proficiency level?"  Evidence: 68k LinkedIn postings (OpenML 45952) that
state the years they require AND the seniority the employer chose — the
market's own mapping from years to expected level.

Level mapping (documented assumption, stated in the report):
  Internship, Entry level -> beginner (0)
  Associate               -> intermediate (1)
  Mid-Senior level        -> advanced (2)
  Director, Executive     -> expert (3)

Models compared on a company-disjoint split (same as component 2):
  * ordinal_log   — cumulative logit on log1p(years)
  * ordinal_spline— cumulative logit on a natural cubic spline of years
  * ordinal_monotone_spline — cumulative logit, monotone piecewise-linear
                    spline (non-negative ramp weights)
  * multinomial_spline — unordered multinomial logit on the same spline
Selection: lowest validation log-loss among models whose P(level >= L) never
falls as experience grows (requirement set before fitting); test reported once.  Outputs the full
P(level | months) table (0-30 years, monthly) used at serving and the
experience bands implied by it (where the most likely level changes).

Also used for "Experience not set": the prior is then the marginal level
distribution of the training postings — wide, never a silent "beginner".
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://unused:unused@localhost:1/unused")

import numpy as np
import pandas as pd

from ml.train_job_level import prepare

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "artifacts" / "experience_prior_v1.json"
REPORT = ROOT / "reports" / "experience_prior_report.json"
LEVELS = ("beginner", "intermediate", "advanced", "expert")
MAP = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 3}  # job_level label index -> proficiency
MAX_YEARS = 30


def _knots(x: np.ndarray) -> np.ndarray:
    return np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])


def spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis (Harrell's restricted cubic spline)."""
    x = np.asarray(x, dtype=float)
    k = knots
    def p3(v):
        return np.maximum(v, 0) ** 3
    cols = [x]
    for j in range(len(k) - 2):
        cols.append((p3(x - k[j]) - p3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                     + p3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(cols)


class OrdinalLogit:
    """Cumulative-logit (proportional odds) model, exact gradients (torch L-BFGS).

    monotone=True: the linear predictor is a sum of non-negative weights times
    ramp functions (a monotone piecewise-linear spline), so more experience can
    never lower P(level >= L). The shape between knots is learned."""

    def __init__(self, monotone: bool = False):
        self.monotone = monotone

    def fit(self, X: np.ndarray, y: np.ndarray, K: int = 4):
        import torch

        Xt = torch.tensor(X, dtype=torch.float64)
        yt = torch.tensor(y)
        p = X.shape[1]
        self.w = torch.zeros(p, dtype=torch.float64, requires_grad=True)
        self.c0 = torch.tensor([-1.0], dtype=torch.float64, requires_grad=True)
        self.dc = torch.zeros(K - 2, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.c0, self.dc], max_iter=1000, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            pr = self._proba(Xt)
            loss = -torch.log(pr[torch.arange(len(yt)), yt].clamp_min(1e-12)).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pr = self._proba(Xt)
            self.nll_ = float(-torch.log(pr[torch.arange(len(yt)), yt].clamp_min(1e-12)).sum())
        return self

    def _proba(self, Xt):
        import torch

        beta = torch.nn.functional.softplus(self.w) if self.monotone else self.w
        cut = torch.cat([self.c0, self.c0 + torch.cumsum(torch.exp(self.dc), 0)])
        cdf = torch.sigmoid(cut[None, :] - (Xt @ beta)[:, None])
        ones = torch.ones(len(Xt), 1, dtype=torch.float64)
        cdf = torch.cat([torch.zeros_like(ones), cdf, ones], 1)
        return cdf[:, 1:] - cdf[:, :-1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self._proba(torch.tensor(X, dtype=torch.float64)).numpy()


def ramp_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Monotone piecewise-linear basis: column j rises 0 -> 1 between knot j and j+1."""
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.clip((x - a) / (b - a), 0, 1) for a, b in zip(knots[:-1], knots[1:])])


def monotonicity_violation(table: np.ndarray) -> float:
    """Largest drop of P(level >= L) as experience grows (0 = monotone)."""
    tail = np.cumsum(table[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return float(max(0.0, -np.diff(tail, axis=0).min()))


def _logloss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def _metrics(p, y) -> dict:
    from sklearn.metrics import cohen_kappa_score, f1_score

    pred = p.argmax(1)
    return {"log_loss": round(_logloss(p, y), 4), "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "accuracy": round(float((pred == y).mean()), 4),
            "qwk": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
            "within_one": round(float((np.abs(pred - y) <= 1).mean()), 4)}


def main() -> None:
    from sklearn.linear_model import LogisticRegression

    if ARTIFACT.exists():
        raise SystemExit(f"refusing to overwrite {ARTIFACT}")
    splits = prepare(columns=["years_required"])
    frames = {}
    for s, f in splits.items():
        f = f[f["years_required"].notna() & (f["years_required"] <= MAX_YEARS)].copy()
        f["y"] = f["label"].map(MAP)
        frames[s] = f
    tr, va, te = frames["train"], frames["val"], frames["test"]
    # Experience beyond the 99th percentile of the training postings is too
    # sparse to learn from; it is treated as that percentile (no extrapolation).
    cap = float(np.percentile(tr["years_required"], 99))
    x_tr, x_va, x_te = (np.minimum(f["years_required"].to_numpy(float), cap) for f in (tr, va, te))
    y_tr, y_va, y_te = (f["y"].to_numpy(int) for f in (tr, va, te))
    knots = _knots(x_tr)
    ramp_knots = np.unique(np.concatenate([[0.0], np.quantile(x_tr, np.linspace(0.1, 0.9, 9)), [cap]]))

    models = {}
    m1 = OrdinalLogit().fit(np.log1p(x_tr)[:, None], y_tr)
    models["ordinal_log"] = (m1, lambda x: np.log1p(np.minimum(x, cap))[:, None])
    m2 = OrdinalLogit().fit(spline_basis(x_tr, knots), y_tr)
    models["ordinal_spline"] = (m2, lambda x: spline_basis(np.minimum(x, cap), knots))
    m4 = OrdinalLogit(monotone=True).fit(ramp_basis(x_tr, ramp_knots), y_tr)
    models["ordinal_monotone_spline"] = (m4, lambda x: ramp_basis(np.minimum(x, cap), ramp_knots))
    m3 = LogisticRegression(max_iter=5000, C=10.0).fit(spline_basis(x_tr, knots), y_tr)
    models["multinomial_spline"] = (m3, lambda x: spline_basis(np.minimum(x, cap), knots))

    # baseline: the fixed bands from the original plan (0-2 / 2-4 / 4-7 / 7+), as a hard rule
    def fixed_rule(x):
        lvl = np.digitize(x, [2, 4, 7])
        p = np.full((len(x), 4), 0.02)
        p[np.arange(len(x)), lvl] = 0.94
        return p

    val_scores = {name: _metrics(m.predict_proba(f(x_va)), y_va) for name, (m, f) in models.items()}
    val_scores["fixed_bands_0_2_4_7"] = _metrics(fixed_rule(x_va), y_va)
    # Requirement fixed BEFORE looking at results: the served prior must be
    # monotone (more experience never lowers P(level >= L)). Among models that
    # satisfy it, the lowest validation log loss wins.
    months_grid = np.arange(0, MAX_YEARS * 12 + 1) / 12.0
    violation = {n: round(monotonicity_violation(m.predict_proba(f(months_grid))), 4) for n, (m, f) in models.items()}
    eligible = [n for n in models if violation[n] <= 1e-6]
    chosen = min(eligible, key=lambda n: val_scores[n]["log_loss"])
    m, f = models[chosen]
    test_scores = {name: _metrics(mm.predict_proba(ff(x_te)), y_te) for name, (mm, ff) in models.items()}
    test_scores["fixed_bands_0_2_4_7"] = _metrics(fixed_rule(x_te), y_te)
    test_scores["marginal_prior"] = _metrics(np.tile(np.bincount(y_tr, minlength=4) / len(y_tr), (len(y_te), 1)), y_te)

    months = np.arange(0, MAX_YEARS * 12 + 1)
    table = m.predict_proba(f(months / 12.0))
    modal = table.argmax(1)
    bands = {}
    for lvl in range(4):
        idx = np.where(modal == lvl)[0]
        if len(idx):
            bands[LEVELS[lvl]] = {"from_months": int(idx.min()), "to_months": int(idx.max())}
    marginal = (np.bincount(y_tr, minlength=4) / len(y_tr)).tolist()
    # Display level = the ordinal MEDIAN (first level where the cumulative
    # probability reaches 1/2), the standard point summary of an ordered
    # distribution. The modal level is reported too but skips thin classes.
    median = (np.cumsum(table, axis=1) >= 0.5).argmax(1)
    median_bands = {}
    for lvl in range(4):
        idx = np.where(median == lvl)[0]
        if len(idx):
            median_bands[LEVELS[lvl]] = {"from_months": int(idx.min()), "to_months": int(idx.max())}

    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps({
        "version": "experience_prior_v1", "model": chosen, "levels": LEVELS,
        "p_level_by_month": [[round(float(v), 5) for v in row] for row in table],
        "max_months": int(months[-1]), "years_cap": cap, "not_set_prior": [round(v, 5) for v in marginal],
        "modal_bands_months": bands, "median_bands_months": median_bands,
        "display_rule": "ordinal median of P(level | months)",
        "source": "LinkedIn Job Postings 2023-24 (OpenML 45952): years required vs posting seniority",
    }, indent=1), encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "rows": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "level_mapping": {"Internship/Entry level": "beginner", "Associate": "intermediate",
                          "Mid-Senior level": "advanced", "Director/Executive": "expert"},
        "validation": val_scores, "monotonicity_violation": violation,
        "selection": "lowest validation log loss among monotone models", "chosen": chosen,
        "years_cap_p99": cap, "test": test_scores,
        "modal_bands_months": bands, "median_bands_months": median_bands, "not_set_prior": marginal,
        "p_level_at_years": {str(y): [round(float(v), 3) for v in table[y * 12]] for y in (0, 1, 2, 3, 4, 5, 7, 10, 15)},
    }, indent=2), encoding="utf-8")
    print("val:", json.dumps(val_scores, indent=1))
    print("monotonicity violation:", violation)
    print("chosen:", chosen, "| test:", json.dumps(test_scores[chosen]))
    print("modal bands (months):", bands)
    print("median bands (months):", median_bands)
    for y in (0, 1, 2, 3, 5, 7, 10):
        print(y, "yrs ->", [round(float(v), 3) for v in table[y * 12]])


if __name__ == "__main__":
    main()

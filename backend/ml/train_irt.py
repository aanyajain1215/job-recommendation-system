"""Component 4: fit the explanatory IRT model for the MCQ skill tests.

Data: every answered MCQ in `skill_assessment_items` (real users; nothing
synthetic is trained on). One "person" = one (profile, skill): a user's
ability in Python is a different trait from their ability in SQL, and all
attempts at the same skill share that ability.

Models compared (all with known guessing c = 1/4 for 4 options):
  per_level_rate   baseline: P(correct) = observed rate at that level (no ability)
  rasch_level      common discrimination, difficulty by level only
  lltm_type        common discrimination, difficulty = level + question type
  explanatory_2pl  discrimination per question type, difficulty = level + type  (served model)
  interaction_2pl  difficulty per level x type cell, discrimination per type
Estimation: marginal MAP, 41-node Gauss-Hermite quadrature over theta ~ N(0,1),
L-BFGS (torch). Weakly-informative priors: b ~ N(0, 2^2), log a ~ N(0, 0.5^2),
level gaps share a learned log-normal prior so a level with no answers yet
(e.g. the new expert test) gets the typical gap and is flagged provisional.
Selection: 5-fold cross-validation grouped by person, leave-one-answer-out
predictive log loss (each answer predicted from that person's other answers).
Validation of the estimator: parameter recovery on data simulated from the
fitted model with the real design (clearly a simulation, reported separately).

Usage:
  python -m ml.train_irt --db-url postgresql+psycopg://...   (reads the live DB, read-only)
  python -m ml.train_irt --csv answers.csv                   (person,level,qtype,correct)
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://unused:unused@localhost:1/unused")

import numpy as np
import pandas as pd
import torch

from app.services import irt

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports" / "irt_report.json"
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(41)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
TYPE_IDX = {t: i for i, t in enumerate(irt.TYPES)}
MODELS = ("rasch_level", "lltm_type", "explanatory_2pl", "interaction_2pl")
SERVED = "explanatory_2pl"

SQL = """
select a.profile_id::text || ':' || a.skill_id::text as person, i.difficulty as level,
       i.question_type as qtype, (i.chosen_index = i.correct_index)::int as correct
from skill_assessment_items i join skill_assessments a on a.id = i.assessment_id
where i.chosen_index is not null and i.correct_index is not null and not i.flagged
"""


def load(db_url: str | None, csv: Path | None) -> pd.DataFrame:
    if csv:
        df = pd.read_csv(csv)
    else:
        from sqlalchemy import create_engine, text

        eng = create_engine(db_url)
        with eng.connect() as c:
            df = pd.DataFrame(c.execute(text(SQL)).mappings().all())
    if df.empty:
        return df
    df = df[df["qtype"].isin(irt.TYPES) & df["level"].between(1, 4)].copy()
    df["correct"] = df["correct"].astype(int)
    df["level"] = df["level"].astype(int)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
@dataclass
class Tensors:
    person: torch.Tensor
    level: torch.Tensor   # 0..3
    qtype: torch.Tensor   # 0..3
    y: torch.Tensor
    n_person: int


def to_tensors(df: pd.DataFrame) -> Tensors:
    codes, _ = pd.factorize(df["person"])
    return Tensors(torch.tensor(codes), torch.tensor(df["level"].to_numpy() - 1),
                   torch.tensor(df["qtype"].map(TYPE_IDX).to_numpy()),
                   torch.tensor(df["correct"].to_numpy(), dtype=torch.float64), int(codes.max()) + 1)


class Model(torch.nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        d = torch.float64
        self.b1 = torch.nn.Parameter(torch.tensor(-1.0, dtype=d))
        self.log_gap = torch.nn.Parameter(torch.zeros(3, dtype=d))
        self.gap_mu = torch.nn.Parameter(torch.tensor(0.0, dtype=d))
        self.g = torch.nn.Parameter(torch.zeros(3, dtype=d))          # 4th = -sum
        self.cell = torch.nn.Parameter(torch.zeros(4, 4, dtype=d))     # interaction model only
        self.log_a = torch.nn.Parameter(torch.zeros(4 if kind in ("explanatory_2pl", "interaction_2pl") else 1, dtype=d))

    def b_level(self) -> torch.Tensor:
        return self.b1 + torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(torch.exp(self.log_gap), 0)])

    def g_type(self) -> torch.Tensor:
        if self.kind == "rasch_level":
            return torch.zeros(4, dtype=torch.float64)
        return torch.cat([self.g, -self.g.sum().unsqueeze(0)])

    def a(self) -> torch.Tensor:
        return torch.exp(self.log_a).expand(4)

    def difficulty(self, level, qtype) -> torch.Tensor:
        if self.kind == "interaction_2pl":
            return self.b_level()[level] + self.cell[level, qtype]
        return self.b_level()[level] + self.g_type()[qtype]

    def prob(self, theta, level, qtype) -> torch.Tensor:
        z = self.a()[qtype] * (theta - self.difficulty(level, qtype))
        return irt.GUESS + (1 - irt.GUESS) * torch.sigmoid(z)

    def log_prior(self, observed_levels: set[int]) -> torch.Tensor:
        lp = -0.5 * (self.b1 / 2.0) ** 2
        lp = lp - 0.5 * (((self.log_gap - self.gap_mu) / 0.5) ** 2).sum()
        lp = lp - 0.5 * ((self.g / 1.0) ** 2).sum()
        lp = lp - 0.5 * ((self.log_a / 0.5) ** 2).sum()
        if self.kind == "interaction_2pl":
            lp = lp - 0.5 * ((self.cell / 0.5) ** 2).sum()
        return lp


def marginal_loglik(m: Model, t: Tensors) -> torch.Tensor:
    nodes = torch.tensor(NODES)
    p = m.prob(nodes[None, :], t.level[:, None], t.qtype[:, None])            # [n_resp, Q]
    ll = torch.where(t.y[:, None] > 0, torch.log(p), torch.log1p(-p))
    per_person = torch.zeros(t.n_person, len(NODES), dtype=torch.float64).index_add_(0, t.person, ll)
    return torch.logsumexp(per_person + torch.log(torch.tensor(WEIGHTS))[None, :], dim=1).sum()


def fit(kind: str, df: pd.DataFrame) -> Model:
    torch.manual_seed(0)
    t = to_tensors(df)
    m = Model(kind)
    observed = set(df["level"].unique())
    opt = torch.optim.LBFGS(m.parameters(), lr=0.5, max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-8)

    def closure():
        opt.zero_grad()
        loss = -(marginal_loglik(m, t) + m.log_prior(observed))
        loss.backward()
        return loss

    opt.step(closure)
    return m


def to_params(m: Model, version: str, observed_levels: set[int]) -> irt.IrtParams:
    with torch.no_grad():
        a = m.a().numpy()
        return irt.IrtParams(
            b_level=[round(float(v), 5) for v in m.b_level().numpy()],
            g_type={t: round(float(v), 5) for t, v in zip(irt.TYPES, m.g_type().numpy())},
            a_type={t: round(float(v), 5) for t, v in zip(irt.TYPES, a)},
            version=version,
            provisional_levels=[lvl for lvl in range(1, 5) if lvl not in observed_levels],
        )


# ---------------------------------------------------------------------------
# evaluation: leave-one-answer-out predictive, persons grouped into folds
# ---------------------------------------------------------------------------
def loo_predictions(m: Model, df: pd.DataFrame) -> np.ndarray:
    grid = torch.tensor(irt.GRID)
    prior = -0.5 * grid ** 2
    preds = np.zeros(len(df))
    with torch.no_grad():
        for _, g in df.groupby("person"):
            lv = torch.tensor(g["level"].to_numpy() - 1)
            qt = torch.tensor(g["qtype"].map(TYPE_IDX).to_numpy())
            y = torch.tensor(g["correct"].to_numpy(), dtype=torch.float64)
            p = m.prob(grid[None, :], lv[:, None], qt[:, None])                # [k, G]
            ll = torch.where(y[:, None] > 0, torch.log(p), torch.log1p(-p))
            total = ll.sum(0)
            for j, idx in enumerate(g.index):
                post = torch.softmax(prior + total - ll[j], 0)
                preds[idx] = float((post * p[j]).sum())
    return preds


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score

    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {"log_loss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4),
           "brier": round(float(np.mean((p - y) ** 2)), 4)}
    out["auc"] = round(float(roc_auc_score(y, p)), 4) if len(set(y)) == 2 else None
    return out


def cross_validate(df: pd.DataFrame, folds: int = 5, seed: int = 7) -> dict:
    persons = np.array(df["person"].unique(), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(persons)
    fold_of = {p: i % folds for i, p in enumerate(persons)}
    f = df["person"].map(fold_of).to_numpy()
    preds = {k: np.zeros(len(df)) for k in ("per_level_rate",) + MODELS}
    for k in range(folds):
        tr, te = df[f != k], df[f == k].reset_index()
        if tr.empty or te.empty:
            continue
        rate = tr.groupby("level")["correct"].mean()
        preds["per_level_rate"][te["index"]] = te["level"].map(rate).fillna(tr["correct"].mean()).to_numpy()
        for kind in MODELS:
            m = fit(kind, tr)
            preds[kind][te["index"]] = loo_predictions(m, te.drop(columns="index").reset_index(drop=True))
    y = df["correct"].to_numpy()
    return {k: scores(y, v) for k, v in preds.items()}


# ---------------------------------------------------------------------------
# parameter recovery (SIMULATION, validates the estimator only)
# ---------------------------------------------------------------------------
def recovery(df: pd.DataFrame, true: irt.IrtParams, reps: int = 20, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    persons = df["person"].unique()
    est_b, est_g, est_a = [], [], []
    for _ in range(reps):
        theta = dict(zip(persons, rng.normal(size=len(persons))))
        sim = df.copy()
        p = np.array([float(irt.p_correct(theta[r.person], r.level, r.qtype, true)) for r in sim.itertuples()])
        sim["correct"] = (rng.random(len(sim)) < p).astype(int)
        e = to_params(fit(SERVED, sim), "sim", set(sim["level"].unique()))
        est_b.append(e.b_level)
        est_g.append([e.g_type[t] for t in irt.TYPES])
        est_a.append([e.a_type[t] for t in irt.TYPES])

    def summary(est, truth, names):
        est = np.array(est)
        return {n: {"true": round(float(tv), 3), "mean_est": round(float(est[:, i].mean()), 3),
                    "bias": round(float(est[:, i].mean() - tv), 3),
                    "rmse": round(float(np.sqrt(((est[:, i] - tv) ** 2).mean())), 3)}
                for i, (n, tv) in enumerate(zip(names, truth))}

    observed = sorted(df["level"].unique())
    return {
        "note": "SIMULATION: answers re-drawn from the fitted model on the real design (same people x questions)",
        "reps": reps,
        "b_level": summary(est_b, true.b_level, irt.LEVELS),
        "g_type": summary(est_g, [true.g_type[t] for t in irt.TYPES], irt.TYPES),
        "a_type": summary(est_a, [true.a_type[t] for t in irt.TYPES], irt.TYPES),
        "levels_with_data": [irt.LEVELS[lv - 1] for lv in observed],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-url", default=None)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--version", default="irt_params_v1")
    ap.add_argument("--min-answers", type=int, default=200,
                    help="below this the artifact is NOT written (too little evidence to replace the pass mark)")
    a = ap.parse_args()
    out_path = irt.ARTIFACT_DIR / f"{a.version}.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    df = load(a.db_url, a.csv)
    report: dict = {"answers": int(len(df))}
    if df.empty:
        report["status"] = "no answered MCQ items found"
        print(report)
        return
    report.update({
        "persons": int(df["person"].nunique()),
        "by_level": {irt.LEVELS[k - 1]: int(v) for k, v in df["level"].value_counts().sort_index().items()},
        "by_type": {k: int(v) for k, v in df["qtype"].value_counts().items()},
        "accuracy_by_level": {irt.LEVELS[k - 1]: round(float(v), 3) for k, v in df.groupby("level")["correct"].mean().items()},
    })
    if df["person"].nunique() >= 10:
        report["cross_validation"] = cross_validate(df)
    final = fit(SERVED, df)
    params = to_params(final, a.version, set(df["level"].unique()))
    report["served_model"] = SERVED
    report["params"] = params.__dict__
    report["thresholds_theta"] = dict(zip(irt.LEVELS, [round(v, 3) for v in irt.thresholds(params)]))
    report["reference_score_at_threshold"] = {
        lvl: round(float(irt.reference_score(t, params)), 1) for lvl, t in report["thresholds_theta"].items()}
    report["recovery"] = recovery(df, params)
    enough = len(df) >= a.min_answers
    report["status"] = "artifact written" if enough else (
        f"only {len(df)} answers (< {a.min_answers}): artifact NOT written; tests keep the 5-of-8 pass mark")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    if enough:
        out_path.write_text(json.dumps({**params.__dict__, "source": "skill_assessment_items (real answers)",
                                        "answers": len(df), "persons": int(df["person"].nunique())}, indent=2),
                            encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k not in ("recovery",)}, indent=1, default=float))


if __name__ == "__main__":
    main()

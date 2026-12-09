"""Component 1: criteria ranker for Adzuna jobs — Eligibility-Gated Neural
Additive Model (EG-NAM), trained and compared on human-labelled data.

Data: Resume-JD Fit (8,000 real resume/job pairs, human labels No / Potential
/ Good fit). Split: the repo's job-grouped train/val (`load_splits`) and the
dataset's own test split. Every feature comes from
`app.services.criteria_features` (one implementation for training and
serving); the text-fit feature is out-of-fold on train (`ml.ce_crossfit`), and
job-level probabilities come from the component-2 classifier.

Model (EG-NAM)
--------------
    logit = bias + sum_j f_j(x_j) + sum_(j,k) f_jk(x_j, x_k) - penalty(x)

* f_j: one small network per criterion feature (Agarwal et al., NeurIPS 2021),
  so every feature's effect can be plotted and explained to the user.
  Effects that must be increasing (more skill coverage, better text fit) are
  constrained monotone (positive weights + ReLU).
* f_jk: the pairwise terms are not chosen by hand. They are the top pairs
  found by FAST interaction detection (Lou et al., KDD 2013) in an EBM fitted
  on the training split.
* penalty >= 0: the eligibility gate. Monotone networks over shortfalls
  (years required minus years held; degree required minus degree held, when
  equivalent experience is not accepted) plus a stage-vs-role network
  (graduation timing x predicted job level). Each term is zero when there is
  no shortfall, so the gate can only lower a score and never makes a job
  disappear; how much it lowers the score is learned.
Loss: soft-label BCE (0 / 0.5 / 1) + lambda * ListNet over each job's
candidates. Hyper-parameters are tuned by Optuna on validation NDCG@10; the
final model is a 5-seed ensemble and is temperature-calibrated on validation.

Compared on the untouched test split: logistic regression, EBM, LightGBM
(monotone), XGBoost (rank:ndcg), MLP, cross-encoder only, skill coverage only;
ablations of EG-NAM; job-level bootstrap CIs and paired significance.

Usage:
  python -m ml.train_criteria_ranker features   # build ml/data/criteria/features.parquet
  python -m ml.train_criteria_ranker train
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://unused:unused@localhost:1/unused")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "criteria"
FEATURES = DATA / "features.parquet"
TEXT_FIT = DATA / "text_fit_scores.json"
ART_PT = ROOT / "artifacts" / "criteria_ranker_v1.pt"
ART_JSON = ROOT / "artifacts" / "criteria_ranker_v1.json"
REPORT = ROOT / "reports" / "criteria_ranker_report.json"
# served model, chosen among all candidates on VALIDATION ndcg@10 (`select`)
ART2_JSON = ROOT / "artifacts" / "criteria_ranker_v2.json"
ART2_LGB = ROOT / "artifacts" / "criteria_ranker_v2_lgbm.txt"
SELECTION_REPORT = ROOT / "reports" / "criteria_ranker_selection.json"
SOFT = {0: 0.0, 1: 0.5, 2: 1.0}
SEED = 2026
from app.services.ranking.nam import GATE_STAGE, MONOTONE_UP  # noqa: E402

# which user-facing criterion each feature explains
CRITERION = {
    "skill_coverage": "skills", "has_job_skills": "skills", "job_skill_count_log": "skills",
    "text_fit": "resume_text_fit",
    "candidate_degree": "education", "required_degree": "education", "degree_gap": "education",
    "degree_equivalent_ok": "education",
    "candidate_years": "experience", "candidate_years_known": "experience", "required_years_": "experience",
    "required_years_known": "experience", "years_gap": "experience",
    "years_since_graduation": "graduation_year", "graduation_known": "graduation_year",
    "job_asks_freshers": "career_stage_fit", "job_level_expected": "career_stage_fit",
    "job_level_junior_prob": "career_stage_fit",
}


# ===========================================================================
# 1. features
# ===========================================================================
def build_features() -> None:
    from app.services import criteria_features as cf
    from app.services import job_level
    from ml.resume_jd_fit import load_splits

    if not TEXT_FIT.exists():
        raise SystemExit("run `python -m ml.ce_crossfit` first (text-fit scores)")
    tf = json.loads(TEXT_FIT.read_text(encoding="utf-8"))
    data = load_splits(val_ratio=0.15, seed=42)
    jobs = {}
    for s in ("train", "val", "test"):
        for r in data[s]:
            jobs.setdefault(r["job_key"], r["job_text"])
    keys = list(jobs)
    probs = job_level.predict_proba([("", jobs[k]) for k in keys])
    if probs is None:
        raise SystemExit("job-level classifier artifact missing (run ml.train_job_level)")
    level_of = {k: [float(v) for v in p] for k, p in zip(keys, probs)}
    resume_cache: dict[str, tuple] = {}
    rows = []
    t0 = time.time()
    for s in ("train", "val", "test"):
        assert [[r["resume_key"], r["job_key"]] for r in data[s]] == tf["keys"][s], f"text-fit rows misaligned ({s})"
        for i, r in enumerate(data[s]):
            rk = r["resume_key"]
            if rk not in resume_cache:
                ref = cf.reference_year_of(r["resume_text"])
                resume_cache[rk] = (set(cf.skills_in(r["resume_text"])), ref)
            skills, ref = resume_cache[rk]
            f = cf.build(candidate_text=r["resume_text"], candidate_skills=skills, job_title="",
                         job_text=r["job_text"], text_fit=tf[s][i], job_level_probs=level_of[r["job_key"]],
                         reference_year=ref)
            rows.append({"split": s, "job": r["job_key"], "resume": rk, "label": int(r["label"]), **f.__dict__})
        print(f"[features] {s} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES, index=False)
    print(df.groupby("split")["label"].value_counts().unstack(), flush=True)
    print(df.drop(columns=["split", "job", "resume"]).describe().T[["mean", "std", "min", "max"]], flush=True)


# ===========================================================================
# 2. metrics
# ===========================================================================
def ndcg_by_job(df: pd.DataFrame, score: np.ndarray, k: int) -> np.ndarray:
    from sklearn.metrics import ndcg_score

    out = []
    for _, idx in df.groupby("job").indices.items():
        y = df["label"].to_numpy()[idx]
        if len(idx) < 2 or y.max() == y.min():
            continue
        out.append(ndcg_score([y], [score[idx]], k=k))
    return np.array(out)


def evaluate(df: pd.DataFrame, score: np.ndarray, prob: np.ndarray | None = None) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    y = df["label"].to_numpy()
    out = {
        "ndcg@5": round(float(ndcg_by_job(df, score, 5).mean()), 4),
        "ndcg@10": round(float(ndcg_by_job(df, score, 10).mean()), 4),
        "auc_any_fit": round(float(roc_auc_score(y >= 1, score)), 4),
        "auc_good_fit": round(float(roc_auc_score(y == 2, score)), 4),
        "spearman": round(float(spearmanr(y, score).statistic), 4),
    }
    if prob is not None:
        t = np.vectorize(SOFT.get)(y)
        out["brier_soft"] = round(float(np.mean((prob - t) ** 2)), 4)
        out["ece_any_fit"] = round(ece(prob, (y >= 1).astype(float)), 4)
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def bootstrap(df: pd.DataFrame, scores: dict[str, np.ndarray], ref: str, k: int = 10, reps: int = 2000) -> dict:
    """Job-level bootstrap: 95% CI of NDCG@k and paired difference vs `ref`."""
    rng = np.random.default_rng(SEED)
    per_job = {name: ndcg_by_job(df, s, k) for name, s in scores.items()}
    n = len(per_job[ref])
    draws = rng.integers(0, n, size=(reps, n))
    out = {}
    for name, v in per_job.items():
        means = v[draws].mean(1)
        diff = (per_job[ref] - v)[draws].mean(1)
        out[name] = {
            f"ndcg@{k}": round(float(v.mean()), 4),
            "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
            f"diff_{ref}_minus_this": round(float((per_job[ref] - v).mean()), 4),
            "diff_ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
            "p_one_sided": round(float((diff <= 0).mean()), 4) if name != ref else None,
        }
    return out


# ===========================================================================
# 3. EG-NAM
# ===========================================================================
def _torch():
    import torch

    return torch


def make_nam_class():
    from app.services.ranking.nam import EGNAM  # one definition for training and serving

    return EGNAM


@dataclass
class Prepared:
    x: np.ndarray       # standardized
    raw: np.ndarray     # unstandardized (gate)
    y: np.ndarray       # soft targets
    job: np.ndarray     # job index for listwise loss


def prepare(df: pd.DataFrame, names: list[str], mu: np.ndarray, sd: np.ndarray) -> Prepared:
    raw = df[names].to_numpy(float)
    return Prepared((raw - mu) / sd, raw, df["label"].map(SOFT).to_numpy(float), pd.factorize(df["job"])[0])


def train_nam(tr: Prepared, names, pairs, hp: dict, seed: int, use_gate: bool = True, epochs: int | None = None):
    torch = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    EGNAM = make_nam_class()
    m = EGNAM(names, pairs, hp, use_gate)
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    X, R, Y = (torch.tensor(a, dtype=torch.float32) for a in (tr.x, tr.raw, tr.y))
    jobs = np.unique(tr.job)
    by_job = {j: np.where(tr.job == j)[0] for j in jobs}
    rng = np.random.default_rng(seed)
    for _ in range(epochs or hp["epochs"]):
        m.train()
        order = rng.permutation(jobs)
        for b in range(0, len(order), hp["jobs_per_batch"]):
            idx_groups = [by_job[j] for j in order[b:b + hp["jobs_per_batch"]]]
            idx = np.concatenate(idx_groups)
            logit, terms = m(X[idx], R[idx])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, Y[idx])
            if hp["listnet"] > 0:
                ln, start = 0.0, 0
                for g in idx_groups:
                    s, t = logit[start:start + len(g)], Y[idx][start:start + len(g)]
                    start += len(g)
                    if len(g) > 1 and t.max() > t.min():
                        ln = ln - (torch.softmax(t * 5.0, 0) * torch.log_softmax(s, 0)).sum()
                loss = loss + hp["listnet"] * ln / len(idx_groups)
            loss = loss + hp["output_penalty"] * (terms ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m


def nam_logits(models, p: Prepared) -> np.ndarray:
    torch = _torch()
    with torch.no_grad():
        X, R = torch.tensor(p.x, dtype=torch.float32), torch.tensor(p.raw, dtype=torch.float32)
        return np.mean([m(X, R)[0].numpy() for m in models], 0)


def fit_temperature(logit: np.ndarray, y_soft: np.ndarray) -> tuple[float, float]:
    from scipy.optimize import minimize

    def nll(v):
        p = 1 / (1 + np.exp(-(v[0] * logit + v[1])))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(y_soft * np.log(p) + (1 - y_soft) * np.log(1 - p))

    r = minimize(nll, [1.0, 0.0], method="Nelder-Mead")
    return float(r.x[0]), float(r.x[1])


# ===========================================================================
# 4. training run
# ===========================================================================
def detect_pairs(tr: pd.DataFrame, names: list[str], k: int) -> tuple[list[tuple[str, str]], object]:
    from interpret.glassbox import ExplainableBoostingRegressor

    ebm = ExplainableBoostingRegressor(feature_names=names, interactions=max(k, 10), random_state=SEED)
    ebm.fit(tr[names].to_numpy(float), tr["label"].map(SOFT).to_numpy(float))
    imp = ebm.term_importances()
    pair_terms = [(imp[i], ebm.term_names_[i]) for i in range(len(imp)) if " & " in ebm.term_names_[i]]
    pair_terms.sort(reverse=True)
    pairs = [tuple(t.split(" & ")) for _, t in pair_terms[:k]]
    return pairs, ebm


def run_train(n_trials: int = 40) -> None:
    import optuna
    import torch

    for p in (ART_PT, ART_JSON):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    df = pd.read_parquet(FEATURES)
    names = [c for c in df.columns if c not in ("split", "job", "resume", "label")]
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    mu = tr[names].to_numpy(float).mean(0)
    sd = tr[names].to_numpy(float).std(0) + 1e-6
    P = {s: prepare(f, names, mu, sd) for s, f in (("train", tr), ("val", va), ("test", te))}
    report: dict = {"rows": {s: int(len(f)) for s, f in (("train", tr), ("val", va), ("test", te))},
                    "jobs": {s: int(f.job.nunique()) for s, f in (("train", tr), ("val", va), ("test", te))},
                    "features": names}

    # ---- interaction detection (FAST via EBM) ------------------------------------------------
    pairs_all, ebm = detect_pairs(tr, names, 8)
    report["detected_pairs_ranked"] = [" x ".join(p) for p in pairs_all]

    # ---- Optuna on validation NDCG@10 ---------------------------------------------------------
    def objective(trial):
        hp = {
            "hidden": trial.suggest_categorical("hidden", [16, 32, 64]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "feature_dropout": trial.suggest_float("feature_dropout", 0.0, 0.2),
            "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "output_penalty": trial.suggest_float("output_penalty", 1e-5, 1e-1, log=True),
            "listnet": trial.suggest_float("listnet", 0.0, 2.0),
            "epochs": trial.suggest_int("epochs", 10, 60),
            "jobs_per_batch": trial.suggest_categorical("jobs_per_batch", [4, 8, 16]),
            "n_pairs": trial.suggest_int("n_pairs", 0, 6),
        }
        m = train_nam(P["train"], names, pairs_all[:hp["n_pairs"]], hp, SEED)
        return float(ndcg_by_job(va, nam_logits([m], P["val"]), 10).mean())

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials)
    hp = dict(study.best_params)
    pairs = pairs_all[:hp["n_pairs"]]
    print(f"[nam] best val ndcg@10 {study.best_value:.4f} {hp} ({time.time() - t0:.0f}s)", flush=True)
    report["nam_tuning"] = {"trials": n_trials, "best_val_ndcg@10": round(study.best_value, 4), "best_params": hp}

    seeds = [SEED + i for i in range(5)]
    ens = [train_nam(P["train"], names, pairs, hp, s) for s in seeds]
    T, c = fit_temperature(nam_logits(ens, P["val"]), P["val"].y)
    calib = lambda lg: 1 / (1 + np.exp(-(T * lg + c)))  # noqa: E731
    # "Strong match" cut-off, chosen on VALIDATION: the calibrated P(fit) that
    # maximises F1 for the human "Good fit" label.
    from sklearn.metrics import f1_score  # noqa: PLC0415

    pv = calib(nam_logits(ens, P["val"]))
    yv_good = (va["label"].to_numpy() == 2)
    grid = np.unique(np.round(pv, 3))
    f1s = [(f1_score(yv_good, pv >= t), t) for t in grid]
    best_f1, strong_threshold = max(f1s)

    scores_val, scores_te, probs_te = {}, {}, {}
    lg_te = nam_logits(ens, P["test"])
    scores_te["eg_nam"], probs_te["eg_nam"] = lg_te, calib(lg_te)
    scores_val["eg_nam"] = nam_logits(ens, P["val"])

    # ---- ablations (same hyper-parameters, 5 seeds each) -------------------------------------
    abl = {
        "eg_nam_no_gate": dict(use_gate=False, drop=[]),
        "eg_nam_no_pairs": dict(use_gate=True, drop=[], no_pairs=True),
        "eg_nam_no_text_fit": dict(use_gate=True, drop=["text_fit"]),
        "eg_nam_no_job_level": dict(use_gate=True, drop=["job_level_expected", "job_level_junior_prob"]),
        "eg_nam_no_education": dict(use_gate=True, drop=["candidate_degree", "required_degree", "degree_gap",
                                                          "degree_equivalent_ok"]),
        "eg_nam_no_experience": dict(use_gate=True, drop=["candidate_years", "candidate_years_known",
                                                           "required_years_", "required_years_known", "years_gap"]),
        "eg_nam_no_graduation": dict(use_gate=True, drop=["years_since_graduation", "graduation_known"]),
    }
    for name, cfg in abl.items():
        # a dropped feature is held at its training mean (0 after standardisation) and its raw value
        # zeroed so neither the additive part nor the gate can see it
        keep_pairs = [] if cfg.get("no_pairs") else [p for p in pairs if not set(p) & set(cfg["drop"])]
        Pm = {}
        for s in P:
            x, raw = P[s].x.copy(), P[s].raw.copy()
            for d in cfg["drop"]:
                x[:, names.index(d)] = 0.0
                raw[:, names.index(d)] = 0.0
            Pm[s] = Prepared(x, raw, P[s].y, P[s].job)
        ms = [train_nam(Pm["train"], names, keep_pairs, hp, s, use_gate=cfg["use_gate"]) for s in seeds]
        scores_te[name] = nam_logits(ms, Pm["test"])
        scores_val[name] = nam_logits(ms, Pm["val"])
        print(f"[ablation] {name} test ndcg@10 {ndcg_by_job(te, scores_te[name], 10).mean():.4f}", flush=True)

    # ---- baselines --------------------------------------------------------------------------
    Xtr, Xva, Xte = P["train"].x, P["val"].x, P["test"].x
    ytr_soft, ytr = P["train"].y, tr["label"].to_numpy()
    base = fit_baselines(Xtr, ytr_soft, ytr, Xva, va, Xte, te, tr, names, ebm, n_trials)
    for name, (sv, st, info) in base.items():
        scores_val[name], scores_te[name] = sv, st
        report.setdefault("baseline_tuning", {})[name] = info
    scores_te["cross_encoder_only"] = te["text_fit"].to_numpy()
    scores_val["cross_encoder_only"] = va["text_fit"].to_numpy()
    scores_te["skill_coverage_only"] = te["skill_coverage"].to_numpy() + 1e-3 * te["text_fit"].to_numpy()
    scores_val["skill_coverage_only"] = va["skill_coverage"].to_numpy() + 1e-3 * va["text_fit"].to_numpy()

    report["validation"] = {k: evaluate(va, v) for k, v in scores_val.items()}
    report["test"] = {k: evaluate(te, v, probs_te.get(k)) for k, v in scores_te.items()}
    report["test_bootstrap_ndcg@10"] = bootstrap(te, scores_te, "eg_nam", 10)
    report["test_bootstrap_ndcg@5"] = bootstrap(te, scores_te, "eg_nam", 5)
    report["calibration"] = {"temperature": round(T, 4), "shift": round(c, 4), "fitted_on": "validation"}
    pt = calib(lg_te)
    yt_good = te["label"].to_numpy() == 2
    from sklearn.metrics import precision_score, recall_score  # noqa: PLC0415

    report["strong_match_threshold"] = {
        "value": float(strong_threshold), "chosen_on": "validation, max F1 for 'Good fit'",
        "val_f1": round(float(best_f1), 4),
        "test_precision": round(float(precision_score(yt_good, pt >= strong_threshold, zero_division=0)), 4),
        "test_recall": round(float(recall_score(yt_good, pt >= strong_threshold)), 4),
        "test_f1": round(float(f1_score(yt_good, pt >= strong_threshold)), 4),
    }

    # ---- explanation: average |contribution| by criterion on test ----------------------------
    with torch.no_grad():
        terms = np.mean([m(torch.tensor(P["test"].x, dtype=torch.float32),
                           torch.tensor(P["test"].raw, dtype=torch.float32))[1].numpy() for m in ens], 0)
    tnames = ens[0].term_names()
    share = np.abs(terms).mean(0)
    by_crit: dict[str, float] = {}
    for n, v in zip(tnames, share):
        key = CRITERION.get(n, "eligibility_gate" if n.startswith("gate:") else f"interaction: {n}")
        by_crit[key] = by_crit.get(key, 0.0) + float(v)
    tot = sum(by_crit.values())
    report["learned_importance_by_criterion"] = {k: round(v / tot, 4) for k, v in sorted(by_crit.items(), key=lambda kv: -kv[1])}
    report["shape_functions"] = shape_functions(ens, names, mu, sd, tr)

    # ---- save -------------------------------------------------------------------------------
    torch.save({"state_dicts": [m.state_dict() for m in ens], "hp": hp, "pairs": pairs, "names": names,
                "mu": mu.tolist(), "sd": sd.tolist()}, ART_PT)
    ART_JSON.write_text(json.dumps({
        "version": "criteria_ranker_v1", "model": "EG-NAM (5-seed ensemble)", "names": names,
        "pairs": [list(p) for p in pairs], "hp": hp, "temperature": T, "shift": c,
        "strong_match_threshold": float(strong_threshold),
        "criterion_of_feature": CRITERION, "weights_file": ART_PT.name,
        "trained_on": "Resume-JD Fit (human labels), job-grouped split",
        "test_ndcg@10": report["test"]["eg_nam"]["ndcg@10"],
        "importance_by_criterion": report["learned_importance_by_criterion"],
        "test_metrics": {k: report["test"]["eg_nam"][k] for k in ("ndcg@10", "ndcg@5", "auc_any_fit")},
        "strong_match": report["strong_match_threshold"],
    }, indent=2, default=float), encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    summary = {k: (v["ndcg@10"], v["ndcg@5"], v["auc_any_fit"]) for k, v in report["test"].items()}
    for k, v in sorted(summary.items(), key=lambda kv: -kv[1][0]):
        print(f"{k:28s} ndcg@10 {v[0]:.4f} ndcg@5 {v[1]:.4f} auc {v[2]:.4f}")
    print(json.dumps(report["learned_importance_by_criterion"], indent=1))


def shape_functions(ens, names, mu, sd, tr: pd.DataFrame) -> dict:
    """Each feature's learned effect over its observed range (for the report and plots)."""
    torch = _torch()
    out = {}
    for i, n in enumerate(names):
        lo, hi = np.percentile(tr[n], [1, 99])
        grid = np.unique(np.linspace(lo, hi, 25))
        z = torch.tensor(((grid - mu[i]) / sd[i])[:, None], dtype=torch.float32)
        with torch.no_grad():
            vals = np.mean([m.f[i](z).numpy() for m in ens], 0)
        out[n] = {"x": [round(float(v), 3) for v in grid], "effect": [round(float(v - vals.mean()), 4) for v in vals]}
    return out


def fit_baselines(Xtr, ytr_soft, ytr, Xva, va, Xte, te, tr, names, ebm, n_trials) -> dict:
    import lightgbm as lgb
    import optuna
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPRegressor

    out = {}
    val_ndcg = lambda s: float(ndcg_by_job(va, s, 10).mean())

    # logistic regression on "any fit" with C tuned on validation
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        lr = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr >= 1)
        s = val_ndcg(lr.decision_function(Xva))
        if best is None or s > best[0]:
            best = (s, C, lr)
    out["logistic_regression"] = (best[2].decision_function(Xva), best[2].decision_function(Xte), {"C": best[1]})

    # EBM was fitted on raw (unstandardised) features during interaction detection
    out["ebm"] = (ebm.predict(va[names].to_numpy(float)), ebm.predict(te[names].to_numpy(float)), {"interactions": 10})

    # LightGBM lambdarank, monotone in skill coverage and text fit
    grp = lambda frame: frame.groupby("job", sort=False).size().to_numpy()
    tr_sorted = tr.reset_index(drop=True)
    mono = [1 if n in MONOTONE_UP else 0 for n in names]

    def lgb_obj(trial):
        params = {
            "objective": "lambdarank", "verbosity": -1, "monotone_constraints": mono, "seed": SEED,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True),
        }
        n_round = trial.suggest_int("n_round", 50, 600)
        order = np.argsort(tr_sorted["job"].to_numpy(), kind="stable")
        d = lgb.Dataset(Xtr[order], ytr[order], group=grp(tr_sorted.iloc[order]))
        m = lgb.train(params, d, n_round)
        trial.set_user_attr("model", m)
        return val_ndcg(m.predict(Xva))

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(lgb_obj, n_trials=n_trials)
    m = st.best_trial.user_attrs["model"]
    out["lightgbm_lambdarank_monotone"] = (m.predict(Xva), m.predict(Xte), st.best_params)

    def xgb_obj(trial):
        params = {
            "objective": "rank:ndcg", "seed": SEED, "tree_method": "hist",
            "eta": trial.suggest_float("eta", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "lambda": trial.suggest_float("lambda", 1e-3, 10, log=True),
        }
        n_round = trial.suggest_int("n_round", 50, 600)
        order = np.argsort(tr_sorted["job"].to_numpy(), kind="stable")
        d = xgb.DMatrix(Xtr[order], ytr[order])
        d.set_group(grp(tr_sorted.iloc[order]))
        mm = xgb.train(params, d, n_round)
        trial.set_user_attr("model", mm)
        return val_ndcg(mm.predict(xgb.DMatrix(Xva)))

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(xgb_obj, n_trials=n_trials)
    mm = st.best_trial.user_attrs["model"]
    out["xgboost_rank_ndcg"] = (mm.predict(xgb.DMatrix(Xva)), mm.predict(xgb.DMatrix(Xte)), st.best_params)

    best = None
    for h in ((64,), (128, 64)):
        for a in (1e-4, 1e-2):
            mlp = MLPRegressor(hidden_layer_sizes=h, alpha=a, max_iter=500, early_stopping=True, random_state=SEED)
            mlp.fit(Xtr, ytr_soft)
            s = val_ndcg(mlp.predict(Xva))
            if best is None or s > best[0]:
                best = (s, {"hidden": h, "alpha": a}, mlp)
    out["mlp"] = (best[2].predict(Xva), best[2].predict(Xte), best[1])
    return out


# ===========================================================================
# 5. model selection (validation only) and the served artifact
# ===========================================================================
def _platt_metrics(p: np.ndarray, y_soft: np.ndarray, y_label: np.ndarray) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss  # noqa: PLC0415

    any_fit = (y_label >= 1).astype(int)
    return {"log_loss_any_fit": round(float(log_loss(any_fit, np.clip(p, 1e-7, 1 - 1e-7))), 4),
            "brier_any_fit": round(float(brier_score_loss(any_fit, p)), 4),
            "ece_soft": round(float(ece(p, y_soft)), 4)}


def run_select() -> None:
    """Pick the served fit model by validation NDCG@10 among every candidate
    trained in `train` (EG-NAM, its ablations excluded, and all baselines),
    rebuild the winner, calibrate it and choose the strong-match cut-off on
    validation, and report test numbers once. Never overwrites artifacts."""
    import lightgbm as lgb
    from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score  # noqa: PLC0415

    for p in (ART2_JSON, ART2_LGB):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    candidates = {k: v for k, v in rep["validation"].items()
                  if not k.startswith("eg_nam_no_") and k not in ("cross_encoder_only", "skill_coverage_only")}
    ranked = sorted(candidates.items(), key=lambda kv: -kv[1]["ndcg@10"])
    winner = ranked[0][0]
    print("[select] validation ndcg@10:", {k: v["ndcg@10"] for k, v in ranked}, flush=True)
    if winner != "lightgbm_lambdarank_monotone":
        raise SystemExit(f"validation winner is {winner}; only the LightGBM and EG-NAM servers are implemented")

    df = pd.read_parquet(FEATURES)
    names = [c for c in df.columns if c not in ("split", "job", "resume", "label")]
    assert names == rep["features"], "feature set changed since `train`"
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    mu = tr[names].to_numpy(float).mean(0)
    sd = tr[names].to_numpy(float).std(0) + 1e-6
    P = {s: prepare(f, names, mu, sd) for s, f in (("train", tr), ("val", va), ("test", te))}

    hp = dict(rep["baseline_tuning"]["lightgbm_lambdarank_monotone"])
    n_round = int(hp.pop("n_round"))
    params = {"objective": "lambdarank", "verbosity": -1, "seed": SEED,
              "monotone_constraints": [1 if n in MONOTONE_UP else 0 for n in names], **hp}
    order = np.argsort(tr["job"].to_numpy(), kind="stable")
    group = tr.iloc[order].groupby("job", sort=False).size().to_numpy()
    model = lgb.train(params, lgb.Dataset(P["train"].x[order], tr["label"].to_numpy()[order], group=group), n_round)
    sv, st = model.predict(P["val"].x), model.predict(P["test"].x)
    val_ndcg = float(ndcg_by_job(va, sv, 10).mean())
    reported = rep["validation"]["lightgbm_lambdarank_monotone"]["ndcg@10"]
    print(f"[select] rebuilt LightGBM val ndcg@10 {val_ndcg:.4f} (tuning run: {reported})", flush=True)
    if abs(val_ndcg - reported) > 2e-3:
        raise SystemExit("rebuilt model does not reproduce the tuned validation score")

    # P(fit): Platt scaling of the ranking score, fitted on validation soft labels
    a, b = fit_temperature(sv, P["val"].y)
    calib = lambda s: 1 / (1 + np.exp(-(a * s + b)))  # noqa: E731
    pv, pt = calib(sv), calib(st)
    yv_good, yt_good = va["label"].to_numpy() == 2, te["label"].to_numpy() == 2
    # Strong match: the feed shows ONLY these, so precision matters more than
    # recall -> F0.5 for "Good fit", maximised on validation.
    grid = np.unique(np.round(pv, 3))
    best_f, thr = max((fbeta_score(yv_good, pv >= t, beta=0.5, zero_division=0), float(t)) for t in grid)

    # the EG-NAM it replaces, on the same footing (its calibration came from `train`)
    nam_meta = json.loads(ART_JSON.read_text(encoding="utf-8")) if ART_JSON.exists() else None

    # explanation: TreeSHAP contributions (they sum exactly to the raw score), grouped by criterion
    contrib = model.predict(P["test"].x, pred_contrib=True)[:, :-1]
    by_crit: dict[str, float] = {}
    for n, v in zip(names, np.abs(contrib).mean(0)):
        by_crit[CRITERION.get(n, "other")] = by_crit.get(CRITERION.get(n, "other"), 0.0) + float(v)
    tot = sum(by_crit.values()) or 1.0
    importance = {k: round(v / tot, 4) for k, v in sorted(by_crit.items(), key=lambda kv: -kv[1])}

    scores_te = {"lightgbm_lambdarank_monotone": st}
    if ART_PT.exists():  # EG-NAM test scores, for a paired comparison
        import torch

        from app.services.ranking.nam import EGNAM

        blob = torch.load(ART_PT, map_location="cpu", weights_only=False)
        ens = []
        for state in blob["state_dicts"]:
            m = EGNAM(blob["names"], [tuple(p) for p in blob["pairs"]], blob["hp"])
            m.load_state_dict(state)
            m.eval()
            ens.append(m)
        scores_te["eg_nam"] = nam_logits(ens, P["test"])
    test = {"lightgbm_lambdarank_monotone": evaluate(te, st, pt)}
    test["lightgbm_lambdarank_monotone"].update(_platt_metrics(pt, P["test"].y, te["label"].to_numpy()))
    strong = {
        "value": thr, "chosen_on": "validation, max F0.5 for 'Good fit' (precision-weighted: feed shows only strong)",
        "val_f0.5": round(float(best_f), 4),
        "test_precision_any_fit": round(float(precision_score(te["label"].to_numpy() >= 1, pt >= thr,
                                                              zero_division=0)), 4),
        "test_base_rate_any_fit": round(float((te["label"].to_numpy() >= 1).mean()), 4),
        "test_base_rate_good_fit": round(float(yt_good.mean()), 4),
        "test_precision": round(float(precision_score(yt_good, pt >= thr, zero_division=0)), 4),
        "test_recall": round(float(recall_score(yt_good, pt >= thr)), 4),
        "test_f1": round(float(f1_score(yt_good, pt >= thr)), 4),
        "test_share_flagged": round(float((pt >= thr).mean()), 4),
    }
    # paired bootstrap on test against the other candidates (scores re-derived where cheap)
    for name in ("eg_nam", "xgboost_rank_ndcg", "ebm", "logistic_regression", "mlp"):
        if name in rep["test"]:
            test[name] = rep["test"][name]
    selection = {
        "rule": "highest validation ndcg@10 among full models (ablations and single-signal baselines excluded)",
        "validation_ranking": [{"model": k, **{m: v[m] for m in ("ndcg@10", "ndcg@5", "auc_any_fit")}}
                               for k, v in ranked],
        "winner": winner,
        "rebuilt_val_ndcg@10": round(val_ndcg, 4),
        "test": test,
        "test_bootstrap_ndcg@10": bootstrap(te, scores_te, "lightgbm_lambdarank_monotone", 10),
        "calibration": {"method": "Platt (a*score+b), fitted on validation", "a": round(a, 6), "b": round(b, 6)},
        "strong_match_threshold": strong,
        "importance_by_criterion": importance,
        "replaced": {"model": "eg_nam", "test": rep["test"].get("eg_nam"),
                     "strong_match": nam_meta.get("strong_match") if nam_meta else None,
                     "calibration": rep.get("calibration")},
    }
    model.save_model(str(ART2_LGB))
    ART2_JSON.write_text(json.dumps({
        "version": "criteria_ranker_v2", "model_type": "lightgbm_lambdarank",
        "model": "LightGBM LambdaRank, monotone in skill coverage and text fit (selected on validation)",
        "names": names, "mu": mu.tolist(), "sd": sd.tolist(), "platt_a": a, "platt_b": b,
        "strong_match_threshold": thr, "criterion_of_feature": CRITERION, "weights_file": ART2_LGB.name,
        "params": {**hp, "n_round": n_round}, "monotone_up": list(MONOTONE_UP),
        "trained_on": "Resume-JD Fit (human labels), job-grouped split",
        "importance_by_criterion": importance,
        "test_metrics": {k: test["lightgbm_lambdarank_monotone"][k] for k in ("ndcg@10", "ndcg@5", "auc_any_fit")},
        "strong_match": strong, "selection_report": SELECTION_REPORT.name,
    }, indent=2, default=float), encoding="utf-8")
    SELECTION_REPORT.write_text(json.dumps(selection, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: selection[k] for k in ("winner", "rebuilt_val_ndcg@10", "test_bootstrap_ndcg@10",
                                                "calibration", "strong_match_threshold", "importance_by_criterion")},
                     indent=1, default=float))
    print("test:", json.dumps(test["lightgbm_lambdarank_monotone"], default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "features":
        build_features()
    elif cmd == "select":
        run_select()
    else:
        run_train(int(sys.argv[2]) if len(sys.argv) > 2 else 40)

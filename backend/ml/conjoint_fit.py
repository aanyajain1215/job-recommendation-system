"""Clean + model the conjoint responses (component 3).

Input : the Google-Form CSV export (`responses_SYNTHETIC.csv` today — the
        real export drops in unchanged) + the design tables.
Output: `ml/artifacts/conjoint_preferences_v1.json` (part-worths used by the
        rankers) and `ml/reports/conjoint_report.json`.

Pipeline
1. Parse + de-duplicate: double clicks (identical answers, < 10 min apart)
   keep the first copy; edited re-submissions (same version + profile,
   >= 75 % identical answers, < 60 min apart) keep the LAST copy — the
   respondent's corrected answers.
2. Quality screening (pre-registered rules, reported with counts):
   failed instructed-response check, straight lining (every random task the
   same position), "Neither" to >= 90 % of tasks.  Lexicographic deciders
   are legitimate preferences and are kept.
3. Long format: every random task = 3 alternatives (A, B, Neither), with a
   left-position constant to absorb order bias.
4. Models, all by maximum likelihood (torch, float64, L-BFGS):
     * MNL  — conditional logit;
     * MXL  — panel mixed logit, independent normal random coefficients,
              simulated ML with scrambled Halton draws;
     * LC-K — latent-class logit, K = 2..5, best K by BIC.
   Model choice: holdout hit rate and holdout log-likelihood on the two
   fixed tasks every respondent saw (never used for fitting), tie-break BIC.
   Individual-level predictions for MXL use conditional (posterior) means
   (Revelt & Train), for LC the posterior class weights.
5. Synthetic data only: parameter recovery against the generating truth.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from ml import conjoint_design as cd

torch.set_default_dtype(torch.float64)
REPORT = cd.ROOT / "reports" / "conjoint_report.json"
N_DRAWS = 500
SEED = 7

SEEKER_ROLES = {
    "Final-year student (B.Tech/BE or similar)": "final_year",
    "Student in an earlier year": "earlier_year",
    "Recent graduate (graduated in the last 12 months)": "recent_grad",
    "Working professional (1+ years)": "professional",
}
RECRUITER_ROLES = {"Recruiter / HR", "Technical interviewer / hiring manager", "Faculty / placement officer"}
STAGES = ("final_year", "earlier_year", "recent_grad", "professional")


def _other_role_stage(text: str) -> str | None:
    """Free-text 'Other: ...' roles mapped to a seeker stage when unambiguous."""
    t = text.lower()
    if re.search(r"\b(1st|2nd|3rd|first|second|third)\s*year\b|diploma", t):
        return "earlier_year"
    if re.search(r"dropper|gate|graduat|passed out|20(2[0-6])", t):
        return "recent_grad"
    return None


# ---------------------------------------------------------------------------
# 1-2. Parsing, de-duplication, screening
# ---------------------------------------------------------------------------
def _parse_ts(text: str) -> datetime:
    return datetime.strptime(str(text).replace(" GMT+5:30", ""), "%Y/%m/%d %I:%M:%S %p")


def _task_cols(df: pd.DataFrame, part: str) -> dict[str, str]:
    """Map task id ('1'..'12', 'H1', 'H2', 'R', 'check') -> column name."""
    out: dict[str, str] = {}
    for c in df.columns:
        m = re.match(rf"^{part}(\d+)\. ", c)
        if m:
            out[m.group(1)] = c
        elif c.startswith(f"{part}-H"):
            out[c.split(".")[0].split("-")[1]] = c
        elif c.startswith(f"{part}-last"):
            out["R"] = c
        elif c.startswith(f"{part}-check"):
            out["check"] = c
    return out


def deduplicate(df: pd.DataFrame, answer_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["_t"] = df["Timestamp"].map(_parse_ts)
    df = df.sort_values("_t").reset_index(drop=True)
    profile_cols = [c for c in df.columns if c not in answer_cols and c not in ("Timestamp", "_t")
                    and not c.startswith("Anything else")]
    drop: set[int] = set()
    stats = {"double_click": 0, "edited_resubmission": 0}
    for i in range(len(df)):
        if i in drop:
            continue
        for j in range(i + 1, len(df)):
            if j in drop:
                continue
            gap = (df.at[j, "_t"] - df.at[i, "_t"]).total_seconds() / 60.0
            if gap > 60:
                break
            if not all((pd.isna(df.at[i, c]) and pd.isna(df.at[j, c])) or df.at[i, c] == df.at[j, c]
                       for c in profile_cols):
                continue
            a = df.loc[i, answer_cols].fillna("").tolist()
            b = df.loc[j, answer_cols].fillna("").tolist()
            n = sum(1 for x in a if x)
            same = sum(1 for x, y in zip(a, b) if x and x == y)
            if a == b and gap < 10:
                drop.add(j)
                stats["double_click"] += 1
            elif n and same / n >= 0.75:
                drop.add(i)  # keep the corrected, later copy
                stats["edited_resubmission"] += 1
                break
    kept = df.drop(index=sorted(drop)).drop(columns="_t").reset_index(drop=True)
    return kept, stats


def screen(df: pd.DataFrame, part: str, check_answer: str) -> tuple[pd.DataFrame, dict]:
    cols = _task_cols(df, part)
    random_cols = [cols[k] for k in sorted((k for k in cols if k.isdigit()), key=int)]
    flags = pd.DataFrame(index=df.index)
    flags["attention_fail"] = df[cols["check"]] != check_answer
    answers = df[random_cols]
    first_two = {"A": ("Job A", "Job B"), "B": ("Candidate A", "Candidate B")}[part]
    flags["straightline"] = answers.apply(lambda r: r.nunique() == 1 and r.iloc[0] in first_two, axis=1)
    neither = answers.apply(lambda r: r.str.startswith("Neither").mean(), axis=1)
    flags["neither_all"] = neither >= 0.9
    flags["excluded"] = flags.any(axis=1)
    report = {k: int(flags[k].sum()) for k in flags.columns}
    report["n_before"] = int(len(df))
    report["n_after"] = int((~flags["excluded"]).sum())
    return df[~flags["excluded"]].reset_index(drop=True), report


# ---------------------------------------------------------------------------
# 3. Long format / design matrices
# ---------------------------------------------------------------------------
@dataclass
class ChoiceData:
    X: torch.Tensor          # [N, T, J, K]
    y: torch.Tensor          # [N, T] chosen alternative index
    Xh: torch.Tensor         # holdout tasks [N, H, J, K]
    yh: torch.Tensor
    names: list[str]
    random_idx: list[int]    # coefficients with a random (MXL) component
    covariates: pd.DataFrame


def _a_features(alt: dict | None, stage: str) -> dict[str, float]:
    f: dict[str, float] = {}
    for a in cd.PART_A:
        if a.key == "salary":
            continue
        for lvl in a.levels[1:]:
            f[f"{a.key}={lvl}"] = 1.0 if alt is not None and alt[a.key] == lvl else 0.0
    f["salary_log"] = cd.SALARY_LOG_RATIO[alt["salary"]] if alt is not None else 0.0
    # employment preferences differ by career stage (reference: final_year)
    for s in STAGES[1:]:
        for lvl in ("internship", "contract"):
            f[f"employment_type={lvl}|{s}"] = 1.0 if alt is not None and stage == s and alt["employment_type"] == lvl else 0.0
    f["none"] = 1.0 if alt is None else 0.0
    return f


def _b_features(alt: dict | None, context: str) -> dict[str, float]:
    f: dict[str, float] = {}
    for a in cd.PART_B:
        if a.key == "stage":
            continue
        for lvl in a.levels[1:]:
            if lvl in a.uncoded:
                continue
            f[f"{a.key}={lvl}"] = 1.0 if alt is not None and alt[a.key] == lvl else 0.0
    for ctx in cd.ROLE_CONTEXTS:  # stage utility depends on the role (interaction)
        for lvl in cd.PART_B[3].levels[1:]:
            f[f"stage={lvl}|{ctx}"] = 1.0 if alt is not None and context == ctx and alt["stage"] == lvl else 0.0
        f[f"none|{ctx}"] = 1.0 if alt is None and context == ctx else 0.0
    return f


def _design_lookup(path: Path, part: str) -> dict:
    d = pd.read_csv(path)
    attrs = cd.PART_A if part == "A" else cd.PART_B
    out: dict = {}
    for (v, t), g in d.groupby(["version", "task"]):
        g = g.sort_values("alt")
        alts = [{a.key: r[a.key] for a in attrs} for _, r in g.iterrows()]
        ctx = g["context"].iloc[0] if "context" in g else None
        out[(v, str(t))] = (alts, ctx)
    return out


def build_choice_data(df: pd.DataFrame, part: str) -> ChoiceData:
    design = _design_lookup(cd.DATA_DIR / f"design_part_{part.lower()}.csv", part)
    cols = _task_cols(df, part)
    random_ids = sorted((k for k in cols if k.isdigit()), key=int)
    holdout_ids = sorted(k for k in cols if k.startswith("H"))
    labels = {"A": ("Job A", "Job B"), "B": ("Candidate A", "Candidate B")}[part]

    covs = []
    def featurize(row, task_id):
        alts, ctx = design[(row["Survey version (pre-filled from your link; please do not change)"], task_id)]
        if part == "A":
            stage = row["_stage"]
            feats = [_a_features(alts[0], stage), _a_features(alts[1], stage), _a_features(None, stage)]
        else:
            feats = [_b_features(alts[0], ctx), _b_features(alts[1], ctx), _b_features(None, ctx)]
        for j, f in enumerate(feats):
            f["left"] = 1.0 if j == 0 else 0.0
        ans = row[cols[task_id]]
        y = 0 if ans == labels[0] else 1 if ans == labels[1] else 2
        return feats, y

    if part == "A":
        def stage_of(role: str) -> str | None:
            if role in SEEKER_ROLES:
                return SEEKER_ROLES[role]
            if isinstance(role, str) and role.startswith("Other:"):
                return _other_role_stage(role)
            return None
        df = df.copy()
        df["_stage"] = df["Which of these best describes you?"].map(stage_of)
        df = df[df["_stage"].notna()].reset_index(drop=True)
        covs = df[["_stage"]].rename(columns={"_stage": "stage"})
    else:
        covs = df[["Which of these best describes you?"]].rename(columns={"Which of these best describes you?": "role"})

    X, Y, XH, YH = [], [], [], []
    names: list[str] | None = None
    for _, row in df.iterrows():
        xs, ys = [], []
        for t in random_ids:
            feats, y = featurize(row, t)
            names = names or list(feats[0].keys())
            xs.append([[f[n] for n in names] for f in feats])
            ys.append(y)
        xh, yh = [], []
        for t in holdout_ids:
            feats, y = featurize(row, t)
            xh.append([[f[n] for n in names] for f in feats])
            yh.append(y)
        X.append(xs); Y.append(ys); XH.append(xh); YH.append(yh)
    assert names is not None
    # random coefficients: attribute main effects + "none" constants; fixed:
    # covariate interactions (identified from between-person variation) and the position constant
    random_idx = [i for i, n in enumerate(names) if n != "left" and "|" not in n or n.startswith("none|")]
    return ChoiceData(torch.tensor(X), torch.tensor(Y), torch.tensor(XH), torch.tensor(YH), names, random_idx,
                      covs.reset_index(drop=True))


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
def _lbfgs(params, closure_loss, max_iter=500):
    opt = torch.optim.LBFGS(params, lr=1, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = closure_loss()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return float(closure_loss())


def _hessian_se(fn, theta: torch.Tensor) -> np.ndarray:
    H = torch.autograd.functional.hessian(fn, theta)
    try:
        cov = torch.linalg.inv(H)
        return torch.sqrt(torch.clamp(torch.diagonal(cov), min=0)).numpy()
    except RuntimeError:
        return np.full(theta.numel(), np.nan)


def fit_mnl(d: ChoiceData) -> dict:
    K = d.X.shape[-1]
    beta = torch.zeros(K, requires_grad=True)

    def nll(b=None):
        b = beta if b is None else b
        u = d.X @ b
        return -(torch.log_softmax(u, dim=-1).gather(-1, d.y.unsqueeze(-1))).sum()
    ll = -_lbfgs([beta], nll)
    se = _hessian_se(lambda b: nll(b), beta.detach().clone())
    b = beta.detach()
    ph = torch.softmax(d.Xh @ b, dim=-1)
    return {"model": "MNL", "ll": ll, "k": K, "beta": b.numpy(), "se": se,
            "holdout_probs": ph.numpy(), "n_obs": int(d.y.numel())}


def fit_mxl(d: ChoiceData, n_draws: int = N_DRAWS) -> dict:
    N, T, J, K = d.X.shape
    R = len(d.random_idx)
    halton = qmc.Halton(d=R, scramble=True, seed=SEED).random(n_draws)
    from scipy.stats import norm
    z = torch.tensor(norm.ppf(np.clip(halton, 1e-10, 1 - 1e-10)))      # [D, R]
    mnl = fit_mnl(d)
    mu = torch.tensor(mnl["beta"].copy(), requires_grad=True)
    log_sd = torch.full((R,), math.log(0.3), requires_grad=True)
    ridx = torch.tensor(d.random_idx)

    def betas(m, ls):
        b = m.unsqueeze(0).repeat(n_draws, 1)                          # [D, K]
        b[:, ridx] = b[:, ridx] + z * torch.exp(ls)
        return b

    def person_loglik(m, ls, X, y):
        b = betas(m, ls)                                                # [D, K]
        u = torch.einsum("ntjk,dk->ndtj", X, b)
        lp = torch.log_softmax(u, dim=-1).gather(-1, y[:, None, :, None].expand(-1, n_draws, -1, 1)).squeeze(-1)
        return lp.sum(-1)                                               # [N, D]

    def nll():
        ll_nd = person_loglik(mu, log_sd, d.X, d.y)
        return -(torch.logsumexp(ll_nd, dim=1) - math.log(n_draws)).sum()

    ll = -_lbfgs([mu, log_sd], nll, max_iter=800)
    theta = torch.cat([mu.detach(), log_sd.detach()])

    def nll_theta(th):
        m, ls = th[:K], th[K:]
        ll_nd = person_loglik(m, ls, d.X, d.y)
        return -(torch.logsumexp(ll_nd, dim=1) - math.log(n_draws)).sum()
    se = _hessian_se(nll_theta, theta.clone())

    with torch.no_grad():
        # individual conditional means: weight draws by each person's in-sample likelihood
        ll_nd = person_loglik(mu, log_sd, d.X, d.y)
        w = torch.softmax(ll_nd, dim=1)                                 # [N, D]
        b = betas(mu, log_sd)
        uh = torch.einsum("nhjk,dk->ndhj", d.Xh, b)
        ph = (w[:, :, None, None] * torch.softmax(uh, dim=-1)).sum(1)   # [N, H, J]
        indiv = w @ b                                                   # [N, K]
    return {"model": "MXL", "ll": ll, "k": K + R, "beta": mu.detach().numpy(), "se": se[:K],
            "sd": torch.exp(log_sd).detach().numpy(), "sd_se_log": se[K:], "random_idx": d.random_idx,
            "holdout_probs": ph.numpy(), "individual_beta": indiv.numpy(), "n_obs": int(d.y.numel())}


def fit_lc(d: ChoiceData, K_classes: int, starts: int = 8) -> dict:
    N, T, J, K = d.X.shape
    best = None
    gen = torch.Generator().manual_seed(SEED + K_classes)
    mnl_beta = torch.tensor(fit_mnl(d)["beta"])
    for s in range(starts):
        B = (mnl_beta.unsqueeze(0) + 0.8 * torch.randn(K_classes, K, generator=gen)).requires_grad_(True)
        a = torch.zeros(K_classes, requires_grad=True)

        def nll():
            u = torch.einsum("ntjk,ck->nctj", d.X, B)
            lp = torch.log_softmax(u, -1).gather(-1, d.y[:, None, :, None].expand(-1, K_classes, -1, 1)).squeeze(-1).sum(-1)
            return -torch.logsumexp(lp + torch.log_softmax(a, 0), dim=1).sum()
        try:
            ll = -_lbfgs([B, a], nll, max_iter=600)
        except Exception:  # noqa: BLE001 - a diverged start is skipped
            continue
        if best is None or ll > best[0]:
            best = (ll, B.detach().clone(), a.detach().clone())
    ll, B, a = best
    with torch.no_grad():
        u = torch.einsum("ntjk,ck->nctj", d.X, B)
        lp = torch.log_softmax(u, -1).gather(-1, d.y[:, None, :, None].expand(-1, K_classes, -1, 1)).squeeze(-1).sum(-1)
        post = torch.softmax(lp + torch.log_softmax(a, 0), dim=1)      # [N, C]
        ph = (post[:, :, None, None] * torch.softmax(torch.einsum("nhjk,ck->nchj", d.Xh, B), -1)).sum(1)
        shares = torch.softmax(a, 0)
    return {"model": f"LC-{K_classes}", "ll": ll, "k": K_classes * K + K_classes - 1,
            "class_beta": B.numpy(), "shares": shares.numpy(),
            "beta": (shares[:, None] * B).sum(0).numpy(), "holdout_probs": ph.numpy(),
            "posterior": post.numpy(), "n_obs": int(d.y.numel())}


def evaluate(fit: dict, d: ChoiceData) -> dict:
    ph = fit["holdout_probs"]
    yh = d.yh.numpy()
    hit = float((ph.argmax(-1) == yh).mean())
    ll_h = float(np.log(np.take_along_axis(ph, yh[..., None], -1) + 1e-12).sum())
    n = fit["n_obs"]
    bic = -2 * fit["ll"] + fit["k"] * math.log(n)
    # McFadden rho^2 against equal shares
    ll0 = n * math.log(1 / 3)
    return {"model": fit["model"], "loglik": round(fit["ll"], 3), "params": fit["k"], "bic": round(bic, 2),
            "rho2": round(1 - fit["ll"] / ll0, 4), "holdout_hit_rate": round(hit, 4),
            "holdout_loglik": round(ll_h, 3)}


def importances(names: list[str], beta: np.ndarray, part: str) -> dict[str, float]:
    """Range-based relative attribute importance (share of the utility range)."""
    b = dict(zip(names, beta))
    ranges: dict[str, float] = {}
    attrs = cd.PART_A if part == "A" else cd.PART_B
    for a in attrs:
        if part == "A" and a.key == "salary":
            vals = [b["salary_log"] * cd.SALARY_LOG_RATIO[l] for l in a.levels]
        elif part == "B" and a.key == "stage":
            vals = [0.0] + [np.mean([b[f"stage={l}|{c}"] for c in cd.ROLE_CONTEXTS]) for l in a.levels[1:]]
        else:
            vals = [0.0] + [b.get(f"{a.key}={l}", 0.0) for l in a.levels[1:] if l not in a.uncoded]
        ranges[a.key] = float(max(vals) - min(vals))
    total = sum(ranges.values()) or 1.0
    return {k: round(v / total, 4) for k, v in ranges.items()}


# ---------------------------------------------------------------------------
# 5. Parameter recovery (synthetic data only)
# ---------------------------------------------------------------------------
def recovery(names: list[str], beta: np.ndarray, part: str, kept_rows: pd.DataFrame, truth: dict) -> dict | None:
    if truth is None:
        return None
    if part == "A":
        segs = truth["seeker_segments"]
        shift = truth["seeker_stage_shift"]
        true_mean: dict[str, float] = {}
        resp = [r for r in truth["respondents"] if r["part"] == "seeker" and r["behaviour"] not in
                ("straightline", "random", "neither_heavy")]
        # population means of the attentive generating betas (final-year reference for employment)
        keys = list(next(iter(segs.values()))["beta"].keys())
        for k in keys:
            vals = [r["beta"][k] - (shift[r["stage"]].get(k, 0.0) - shift["final_year"].get(k, 0.0))
                    for r in resp if r["behaviour"] in ("attentive", "late_satisficer")]
            true_mean[k] = float(np.mean(vals))
    else:
        resp = [r for r in truth["respondents"] if r["part"] == "recruiter" and r["behaviour"] in
                ("attentive", "late_satisficer")]
        keys = list(next(iter(truth["recruiter_segments"].values()))["beta"].keys())
        true_mean = {k: float(np.mean([r["beta_base"][k] for r in resp])) for k in keys}
    est = dict(zip(names, beta))
    pairs = [(true_mean[k], est[k]) for k in true_mean if k in est]
    t, e = np.array(pairs).T
    # MNL/MXL estimates are on the logit scale of the noisier human process,
    # so compare after the best common scale factor (scale is not identified).
    scale = float((t @ e) / (e @ e))
    return {
        "compared": len(pairs),
        "pearson_r": round(float(np.corrcoef(t, e)[0, 1]), 4),
        "scale_factor_true_over_est": round(scale, 3),
        "rmse_after_scale": round(float(np.sqrt(np.mean((t - scale * e) ** 2))), 4),
        "true_vs_estimate": {k: [round(true_mean[k], 3), round(est[k], 3)] for k in true_mean if k in est},
    }


def run(responses: Path | None = None, version: str = "conjoint_preferences_v1") -> dict:
    """Fit both parts.  Real survey exports go to a NEW artifact version."""
    responses = responses or cd.DATA_DIR / "responses_SYNTHETIC.csv"
    artifact_path = cd.ROOT / "artifacts" / f"{version}.json"
    df = pd.read_csv(responses, encoding="utf-8-sig", dtype=str)
    synthetic = df.get("data_provenance", pd.Series([""])).astype(str).str.startswith("SYNTHETIC").any()
    truth = json.loads((cd.DATA_DIR / "ground_truth_SYNTHETIC.json").read_text(encoding="utf-8")) if synthetic else None

    role = df["Which of these best describes you?"].fillna("")
    is_rec = role.isin(RECRUITER_ROLES)
    out: dict = {"provenance": "SYNTHETIC" if synthetic else "REAL", "parts": {}}
    if artifact_path.exists():
        prev = json.loads(artifact_path.read_text(encoding="utf-8"))
        # only a deterministic re-run of the same synthetic fit may replace a file
        if not (prev.get("provenance") == "SYNTHETIC" == out["provenance"]):
            raise SystemExit(f"refusing to overwrite {artifact_path}; pass --version <new name>")
    artifact = {"version": version, "provenance": out["provenance"],
                "generated_at": datetime.now().isoformat(timespec="seconds"), "parts": {}}

    for part, sub, check in (("A", df[~is_rec], cd.ATTENTION_A["correct"]), ("B", df[is_rec], cd.ATTENTION_B["correct"])):
        sub = sub.dropna(axis=1, how="all").reset_index(drop=True)
        answer_cols = [c for c in sub.columns if re.match(rf"^{part}(\d+|-H\d|-last|-check)", c)]
        dedup, dstats = deduplicate(sub, answer_cols)
        clean, sstats = screen(dedup, part, check)
        d = build_choice_data(clean, part)
        fits = [fit_mnl(d), fit_mxl(d)] + [fit_lc(d, k) for k in range(2, 6)]
        evals = [evaluate(f, d) for f in fits]
        lc = [e for e in evals if e["model"].startswith("LC")]
        best_lc = min(lc, key=lambda e: e["bic"])["model"]
        candidates = [e for e in evals if not e["model"].startswith("LC") or e["model"] == best_lc]
        chosen = max(candidates, key=lambda e: (e["holdout_hit_rate"], e["holdout_loglik"], -e["bic"]))
        fit = next(f for f in fits if f["model"] == chosen["model"])
        mnl = fits[0]
        part_out = {
            "respondents_raw": int(len(sub)), "dedup": dstats, "screening": sstats,
            "respondents_used": int(d.X.shape[0]), "random_tasks": int(d.X.shape[1]),
            "models": evals, "best_latent_class_by_bic": best_lc, "chosen_model": chosen["model"],
            "chance_hit_rate": round(1 / 3, 4),
            "mnl_coefficients": {n: {"beta": round(float(b), 4), "se": round(float(s), 4)}
                                 for n, b, s in zip(d.names, mnl["beta"], mnl["se"])},
            "importance": importances(d.names, fit["beta"], part),
            "recovery_vs_truth": recovery(d.names, fit["beta"], part, clean, truth),
        }
        if fit["model"] == "MXL":
            part_out["mxl_sd"] = {d.names[i]: round(float(s), 4) for i, s in zip(fit["random_idx"], fit["sd"])}
        if part == "A":
            b = dict(zip(d.names, fit["beta"]))
            # salary-equivalent of each level: % salary change with the same utility
            part_out["salary_equivalent_pct"] = {
                n: round((math.exp(-b[n] / b["salary_log"]) - 1) * 100, 1)
                for n in d.names if "=" in n and "|" not in n
            }
        out["parts"][part] = part_out
        artifact["parts"][part] = {
            "model": fit["model"],
            "coefficients": {n: round(float(v), 5) for n, v in zip(d.names, fit["beta"])},
            "random_sd": part_out.get("mxl_sd"),
            "importance": part_out["importance"],
            "holdout_hit_rate": chosen["holdout_hit_rate"],
        }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    REPORT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Fit the conjoint choice models")
    ap.add_argument("--responses", type=Path, default=None, help="Google Forms CSV export (default: synthetic set)")
    ap.add_argument("--version", default="conjoint_preferences_v1", help="artifact name to write")
    a = ap.parse_args()
    res = run(a.responses, a.version)
    for part, r in res["parts"].items():
        print(f"== part {part}: used {r['respondents_used']} | dedup {r['dedup']} | screening {r['screening']}")
        for e in r["models"]:
            print("  ", e)
        print("   chosen:", r["chosen_model"], "| importance:", r["importance"])
        if r["recovery_vs_truth"]:
            rv = r["recovery_vs_truth"]
            print("   recovery r =", rv["pearson_r"], "rmse_after_scale =", rv["rmse_after_scale"], "scale", rv["scale_factor_true_over_est"])

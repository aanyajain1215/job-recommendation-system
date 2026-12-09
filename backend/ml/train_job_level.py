"""Component 2 — job-level classifier (posting text -> seniority level).

Replaces the regex `map_seniority` as the job-side input of the career-stage
gate.  Data: LinkedIn Job Postings 2023-24 (OpenML 45952), label =
`formatted_experience_level` chosen by the poster (6 ordered classes).

Protocol
* exact-duplicate texts collapsed (majority label; ties dropped);
* COMPANY-disjoint 80/10/10 split (re-posted templates of one company never
  straddle train and test);
* every model is evaluated on two views of the test set:
    - full   : title + description (what native postings provide)
    - snippet: title + first 500 characters (what Adzuna's API returns)
* model selection on validation macro-F1 only; the test split is scored once.

Models
1. rule     — the app's current `map_seniority` (baseline being replaced)
2. tfidf_lr — word 1-2 + char 3-5 TF-IDF, multinomial logistic regression
3. bge_ft   — BAAI/bge-base-en-v1.5 fine-tuned for sequence classification
              (class-weighted CE, 30 % of training texts cut to snippet
              length so the model also works on Adzuna excerpts)
4. ensemble — weighted average of 2 and 3 probabilities, weight tuned on val

Outputs (new files; nothing existing is overwritten)
  ml/artifacts/job_level_classifier_v1/   fine-tuned model (+ label map)
  ml/artifacts/job_level_tfidf_v1.joblib  TF-IDF + LR (ensemble member)
  ml/artifacts/job_level_classifier_v1.json  serving manifest (ensemble weight)
  ml/reports/job_level_classifier_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://unused:unused@localhost:1/unused")

import numpy as np
import pandas as pd

from ml import linkedin_postings as lp

ROOT = Path(__file__).resolve().parent
ART_DIR = ROOT / "artifacts" / "job_level_classifier_v1"
TFIDF_PATH = ROOT / "artifacts" / "job_level_tfidf_v1.joblib"
MANIFEST = ROOT / "artifacts" / "job_level_classifier_v1.json"
REPORT = ROOT / "reports" / "job_level_classifier_report.json"
LABELS = list(lp.LEVELS)
L2I = {l: i for i, l in enumerate(LABELS)}
SNIPPET_CHARS = 500
SEED = 13
_TECH = re.compile(
    r"\b(develop(er|ment)|engineer(ing)?|software|programmer|data|analyst|scientist|machine learning|ml|ai|devops|"
    r"sre|cloud|security|cyber|full[\s-]?stack|front[\s-]?end|back[\s-]?end|web|mobile|android|ios|qa|test(er|ing)|"
    r"architect|it)\b", re.I)


def full_text(title: str, desc: str, limit: int = 4000) -> str:
    return f"{title}. {desc[:limit]}"


def snippet_text(title: str, desc: str) -> str:
    return f"{title}. {desc[:SNIPPET_CHARS]}"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def prepare(seed: int = SEED, columns: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Company-disjoint split. `columns` limits what is loaded (the split itself
    depends only on labels, text hashes and companies, so it is identical)."""
    need = None if columns is None else sorted(set(columns) | {"formatted_experience_level", "text_hash", "group", "title"})
    df = lp.load(columns=need)
    df = df[df["formatted_experience_level"].notna()].copy()
    # collapse exact duplicates: majority label, drop ties
    agg = df.groupby("text_hash")["formatted_experience_level"].agg(lambda s: Counter(s).most_common(2))
    keep_label = {}
    for h, mc in agg.items():
        if len(mc) == 1 or mc[0][1] > mc[1][1]:
            keep_label[h] = mc[0][0]
    df = df[df["text_hash"].isin(keep_label)].drop_duplicates("text_hash").copy()
    df["label"] = df["text_hash"].map(keep_label).map(L2I)
    groups = sorted(df["group"].unique())
    random.Random(seed).shuffle(groups)
    n = len(groups)
    split_of = {g: ("test" if i < 0.1 * n else "val" if i < 0.2 * n else "train") for i, g in enumerate(groups)}
    df["split"] = df["group"].map(split_of)
    df["is_tech"] = df["title"].map(lambda t: bool(_TECH.search(t)))
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

    pred = p.argmax(1) if p.ndim == 2 else p
    out = {
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y, pred, average="weighted")), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "within_one_level": round(float(np.mean(np.abs(pred - y) <= 1)), 4),
        # ordinal agreement (quadratic-weighted kappa): levels are ordered
        "qwk": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
        "per_class_f1": {LABELS[i]: round(float(v), 4) for i, v in
                         enumerate(f1_score(y, pred, average=None, labels=list(range(len(LABELS)))))},
    }
    if p.ndim == 2:
        eps = 1e-12
        out["log_loss"] = round(float(-np.mean(np.log(p[np.arange(len(y)), y] + eps))), 4)
    return out


def evaluate_views(name: str, predict, test: pd.DataFrame) -> dict:
    res = {}
    for view, fn in (("full", full_text), ("snippet", snippet_text)):
        texts = [fn(t, d) for t, d in zip(test["title"], test["description"])]
        p = predict(texts, test)
        y = test["label"].to_numpy()
        res[view] = metrics(y, p)
        tech = test["is_tech"].to_numpy()
        res[f"{view}_tech_subset"] = metrics(y[tech], p[tech])
    return res


# ---------------------------------------------------------------------------
# 1. rule baseline
# ---------------------------------------------------------------------------
_INTERN = re.compile(r"\b(intern|internship|co-?op)\b", re.I)
_DIRECTOR = re.compile(r"\b(director|head of|vp|vice president)\b", re.I)
_EXEC = re.compile(r"\b(chief|ceo|cto|cfo|coo|president|founder)\b", re.I)


def rule_predict(texts: list[str], frame: pd.DataFrame) -> np.ndarray:
    """The app's map_seniority, mapped onto LinkedIn's six classes."""
    from app.services.ingest.parse import map_seniority, parse_years

    out = []
    for text, title in zip(texts, frame["title"]):
        desc = text[len(title) + 2:]
        if _INTERN.search(title):
            out.append(L2I["Internship"]); continue
        if _EXEC.search(title):
            out.append(L2I["Executive"]); continue
        if _DIRECTOR.search(title):
            out.append(L2I["Director"]); continue
        lvl = map_seniority(title, parse_years(desc), desc).value
        out.append(L2I["Entry level"] if lvl == "entry" else L2I["Executive"] if lvl == "executive" else
                   L2I["Director"] if lvl == "lead" else L2I["Mid-Senior level"])
    return np.asarray(out)


# ---------------------------------------------------------------------------
# 2. TF-IDF + logistic regression
# ---------------------------------------------------------------------------
def train_tfidf(train: pd.DataFrame, val: pd.DataFrame):
    """TF-IDF -> one-vs-rest logistic regression (liblinear), C tuned on
    validation macro-F1. Two views: word 1-2-grams over the whole text (years
    asked, "graduate", duties) and character 3-5-grams over the head of the
    posting only (title region: "Sr.", "Intern", "Lead"). Character n-grams
    over full descriptions gave a 65k x 600k matrix with hundreds of millions
    of non-zeros: too large to train on this machine without swapping, and
    seniority wording in the body is already covered by the word view.
    Features are fitted once and reused across the C grid."""
    from app.services.job_level import head_text
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion, Pipeline

    rng = np.random.default_rng(SEED)
    texts = [snippet_text(t, d) if rng.random() < 0.3 else full_text(t, d)
             for t, d in zip(train["title"], train["description"])]
    vtexts = [full_text(t, d) for t, d in zip(val["title"], val["description"])]
    t0 = time.time()
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True,
                                 dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=100000,
                                 preprocessor=head_text, sublinear_tf=True, dtype=np.float32)),
    ])
    Xtr = feats.fit_transform(texts)
    Xva = feats.transform(vtexts)
    # joblib gives workers a read-only memmap of X; liblinear needs float64 CSR
    # with sorted, de-duplicated indices and would otherwise fix it in place
    # ("WRITEBACKIFCOPY base is read-only"). Canonicalise once, share read-only.
    Xtr = Xtr.tocsr().astype(np.float64)
    Xtr.sum_duplicates()
    Xtr.sort_indices()
    print(f"[tfidf] features {Xtr.shape} nnz={Xtr.nnz:,} ({Xtr.data.nbytes / 2**30:.2f} GiB) "
          f"in {time.time() - t0:.0f}s", flush=True)
    best = None
    for C in (2.0, 4.0, 8.0):
        t1 = time.time()
        clf = OneVsRestClassifier(LogisticRegression(C=C, solver="liblinear", class_weight="balanced", max_iter=1000),
                                  n_jobs=3)
        clf.fit(Xtr, train["label"])
        f1 = metrics(val["label"].to_numpy(), clf.predict_proba(Xva))["macro_f1"]
        print(f"[tfidf] C={C} val macro-F1={f1} ({time.time() - t1:.0f}s)", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    pipe = Pipeline([("feats", feats), ("lr", best[2])])
    return pipe, {"C": best[1], "val_macro_f1": best[0], "classifier": "one-vs-rest logistic regression (liblinear)"}


# ---------------------------------------------------------------------------
# 3. fine-tuned BGE
# ---------------------------------------------------------------------------
def train_bge(train: pd.DataFrame, val: pd.DataFrame, args) -> tuple[str, dict]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from ml.resume_jd_fit import use_project_cache

    use_project_cache()
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I,
    ).to(device)

    counts = np.bincount(train["label"], minlength=len(LABELS)).astype(float)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    rng = np.random.default_rng(SEED)
    titles, descs, labels = train["title"].tolist(), train["description"].tolist(), train["label"].tolist()

    def collate(idx):
        texts = [snippet_text(titles[i], descs[i]) if rng.random() < 0.3 else full_text(titles[i], descs[i])
                 for i in idx]
        enc = tok(texts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in idx])
        return enc

    loader = DataLoader(list(range(len(train))), batch_size=args.batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    history, best = [], (-1.0, None)
    ckpt = ART_DIR.parent / ".job_level_ckpt"
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 200 == 0:
                print(f"[bge] epoch {epoch + 1} step {step}/{len(loader)} loss {loss.item():.4f} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        vp = bge_predict_with(model, tok, device, args.max_len,
                              [full_text(t, d) for t, d in zip(val["title"], val["description"])])
        vm = metrics(val["label"].to_numpy(), vp)
        history.append({"epoch": epoch + 1, **{k: vm[k] for k in ("macro_f1", "accuracy", "log_loss")}})
        print(f"[bge] epoch {epoch + 1} val {history[-1]}", flush=True)
        if vm["macro_f1"] > best[0]:
            best = (vm["macro_f1"], epoch + 1)
            model.save_pretrained(ckpt)
            tok.save_pretrained(ckpt)
    return str(ckpt), {"history": history, "best_epoch": best[1], "val_macro_f1": best[0],
                       "train_minutes": round((time.time() - t0) / 60, 1), "device": device}


def bge_predict_with(model, tok, device, max_len, texts, batch: int = 64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits.float()
            out.append(torch.softmax(logits, -1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=320)
    args = ap.parse_args()

    import joblib
    import shutil
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    for p in (ART_DIR, TFIDF_PATH, MANIFEST):
        if p.exists():
            raise SystemExit(f"refusing to overwrite existing artifact {p}")

    splits = prepare()
    train, val, test = splits["train"], splits["val"], splits["test"]
    data_info = {s: {"rows": int(len(f)), "companies": int(f["group"].nunique()),
                     "labels": {LABELS[k]: int(v) for k, v in f["label"].value_counts().sort_index().items()}}
                 for s, f in splits.items()}
    print(json.dumps(data_info, indent=1), flush=True)

    tfidf, tfidf_info = train_tfidf(train, val)
    ckpt, bge_info = train_bge(train, val, args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)

    def p_bge(texts, _f):
        return bge_predict_with(model, tok, device, args.max_len, texts)

    def p_tfidf(texts, _f):
        return tfidf.predict_proba(texts)

    # ensemble weight on validation (full view; snippet view checked in the report)
    vt = [full_text(t, d) for t, d in zip(val["title"], val["description"])]
    vb, vtf = p_bge(vt, val), p_tfidf(vt, val)
    yv = val["label"].to_numpy()
    grid = [round(x, 2) for x in np.linspace(0, 1, 21)]
    scores = {w: metrics(yv, w * vb + (1 - w) * vtf)["macro_f1"] for w in grid}
    w_best = max(scores, key=lambda w: (scores[w], w))
    print(f"[ensemble] val macro-F1 by bge weight: {scores} -> {w_best}", flush=True)

    def p_ens(texts, f):
        return w_best * p_bge(texts, f) + (1 - w_best) * p_tfidf(texts, f)

    results = {
        "rule_map_seniority": evaluate_views("rule", lambda t, f: rule_predict(t, f), test),
        "tfidf_lr": evaluate_views("tfidf", p_tfidf, test),
        "bge_finetuned": evaluate_views("bge", p_bge, test),
        "ensemble": evaluate_views("ens", p_ens, test),
    }
    # choose the served model on VALIDATION only
    val_choice = {"bge_finetuned": metrics(yv, vb)["macro_f1"], "tfidf_lr": metrics(yv, vtf)["macro_f1"],
                  "ensemble": scores[w_best]}
    served = max(val_choice, key=val_choice.get)

    ART_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ckpt, ART_DIR)
    shutil.rmtree(ckpt, ignore_errors=True)
    joblib.dump(tfidf, TFIDF_PATH)
    manifest = {
        "version": "job_level_classifier_v1", "labels": LABELS, "served": served,
        "ensemble_bge_weight": w_best, "max_len": args.max_len, "snippet_chars": SNIPPET_CHARS,
        "model_dir": ART_DIR.name, "tfidf": TFIDF_PATH.name, "base_model": args.base_model,
        "data": "LinkedIn Job Postings 2023-24, OpenML 45952 (CC BY-SA)",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "task": "posting text -> seniority level (6 ordered classes)",
        "data": data_info, "split": "company-disjoint 80/10/10, exact duplicates collapsed",
        "tfidf": tfidf_info, "bge": bge_info, "ensemble_val_grid": scores,
        "validation_macro_f1": val_choice, "served_model": served,
        "test": results, "args": vars(args),
    }, indent=2), encoding="utf-8")
    print(json.dumps({k: {v: results[k][v]["macro_f1"] for v in ("full", "snippet")} for k in results}, indent=1))
    print("served:", served)


if __name__ == "__main__":
    main()

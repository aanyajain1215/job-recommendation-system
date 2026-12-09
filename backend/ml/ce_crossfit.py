"""Out-of-fold cross-encoder (M0) text-fit scores for the criteria ranker.

The production cross-encoder (`ml/artifacts/cross_encoder_finetuned`) was
fine-tuned on the Resume-JD Fit TRAIN split.  Its scores on those same rows
are optimistic, and a ranker trained on them would learn to over-trust text
fit.  Standard remedy (cross-fitting / stacking):

* train rows : 5 folds grouped by JOB; each fold scored by a cross-encoder
               fine-tuned on the other 4 folds with the production recipe
               (ms-marco-MiniLM-L-6-v2, BCE on soft targets 0/0.5/1,
               2 epochs, lr 2e-5, batch 16, max_len 512);
* val / test : scored by the production model, which never saw them —
               exactly what serving does.

Output: ml/.cache-free file `ml/data/criteria/text_fit_scores.json`
(probabilities in [0, 1], keyed by split and row index).  Read-only use of
the existing artifact; nothing in ml/artifacts is written.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np

from ml.resume_jd_fit import SOFT_TARGET, load_splits, use_project_cache

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "criteria" / "text_fit_scores.json"
PROD_CE = ROOT / "artifacts" / "cross_encoder_finetuned"
TMP = ROOT / "data" / "criteria" / "_ce_fold_tmp"
FOLDS = 5
SEED = 42
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _score(model, rows, batch: int = 8) -> list[float]:
    """Probabilities exactly as serving computes them (app.services.cross_encoder:
    raw logits with an Identity activation, then a sigmoid)."""
    import torch

    pairs = [(r["resume_text"], r["job_text"]) for r in rows]
    raw = np.asarray(model.predict(pairs, batch_size=batch, show_progress_bar=False,
                                   activation_fn=torch.nn.Identity()), dtype=float)
    return [float(v) for v in _sigmoid(raw)]


def _train_fold(train_rows, device: str):
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    torch.manual_seed(SEED)
    model = CrossEncoder(BASE, num_labels=1, max_length=512, device=device)
    ds = Dataset.from_dict({
        "sentence1": [r["resume_text"] for r in train_rows],
        "sentence2": [r["job_text"] for r in train_rows],
        "label": [SOFT_TARGET[r["label"]] for r in train_rows],
    })
    steps = max(1, -(-len(train_rows) // 16)) * 2
    args = CrossEncoderTrainingArguments(
        output_dir=str(TMP), num_train_epochs=2.0, per_device_train_batch_size=8, gradient_accumulation_steps=2,
        learning_rate=2e-5, warmup_steps=max(1, int(0.1 * steps)), fp16=device == "cuda",
        save_strategy="no", logging_steps=50, report_to=[], seed=SEED,
    )
    CrossEncoderTrainer(model=model, args=args, train_dataset=ds, loss=BinaryCrossEntropyLoss(model)).train()
    return model


def main() -> None:
    import torch
    from sentence_transformers.cross_encoder import CrossEncoder

    use_project_cache()
    random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_splits(val_ratio=0.15, seed=SEED)
    train, val, test = data["train"], data["val"], data["test"]

    jobs = sorted({r["job_key"] for r in train})
    random.Random(SEED).shuffle(jobs)
    fold_of = {j: i % FOLDS for i, j in enumerate(jobs)}
    oof = [None] * len(train)
    for k in range(FOLDS):
        tr = [r for r in train if fold_of[r["job_key"]] != k]
        held_idx = [i for i, r in enumerate(train) if fold_of[r["job_key"]] == k]
        print(f"[fold {k + 1}/{FOLDS}] train={len(tr)} held={len(held_idx)}", flush=True)
        model = _train_fold(tr, device)
        scores = _score(model, [train[i] for i in held_idx])
        for i, s in zip(held_idx, scores):
            oof[i] = s
        del model
        torch.cuda.empty_cache() if device == "cuda" else None
    shutil.rmtree(TMP, ignore_errors=True)

    prod = CrossEncoder(str(PROD_CE), num_labels=1, max_length=512, device=device)
    out = {
        "note": "train = 5-fold out-of-fold (grouped by job); val/test = production cross-encoder",
        "train": oof, "val": _score(prod, val), "test": _score(prod, test),
        "keys": {s: [[r["resume_key"], r["job_key"]] for r in rows] for s, rows in
                 (("train", train), ("val", val), ("test", test))},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    from sklearn.metrics import roc_auc_score
    for s, rows in (("train", train), ("val", val), ("test", test)):
        y = [1 if r["label"] > 0 else 0 for r in rows]
        print(s, "AUC fit-vs-nofit", round(roc_auc_score(y, out[s]), 4))


if __name__ == "__main__":
    main()

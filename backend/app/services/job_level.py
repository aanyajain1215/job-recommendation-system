"""Job-level classifier at serving time (component 2).

Predicts P(Internship, Entry level, Associate, Mid-Senior level, Director,
Executive) from a posting's title and description. Trained by
ml/train_job_level.py on LinkedIn postings (company-disjoint split); the
manifest says which model won on validation (fine-tuned BGE, TF-IDF + LR, or
their weighted ensemble). The text format is the trainer's
(`"{title}. {description[:4000]}"`) so serving matches training.

Loads lazily and once per process; if the artifact is missing it returns
None and callers use the regex `map_seniority` result. If the fine-tuned
weights are missing (they are git-ignored for size) but the TF-IDF model is
present, the ensemble falls back to the TF-IDF model alone, with a warning.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)

ARTIFACTS = Path(__file__).resolve().parents[2] / "ml" / "artifacts"
MANIFEST = ARTIFACTS / "job_level_classifier_v1.json"
LABELS = ("Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive")
TEXT_LIMIT = 4000

_lock = threading.Lock()
_state: dict | None = None
# the same postings are scored on every search / feed: memoise by text
_CACHE_SIZE = 20000
_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_cache_lock = threading.Lock()


HEAD_CHARS = 160


def head_text(text: str) -> str:
    """Head of a posting text (the title and its first words), lower-cased:
    the character n-gram view of the TF-IDF model reads only this region,
    where seniority markers ("Sr.", "Intern", "Lead", "VP") sit."""
    return text[:HEAD_CHARS].lower()


def _text(title: str, description: str) -> str:
    return f"{title or ''}. {(description or '')[:TEXT_LIMIT]}"


def _load() -> dict | None:
    global _state
    if _state is not None:
        return _state or None
    with _lock:
        if _state is not None:
            return _state or None
        if not MANIFEST.exists():
            _state = {}
            return None
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        st: dict = {"manifest": m}
        if m["served"] in ("tfidf_lr", "ensemble"):
            import joblib

            st["tfidf"] = joblib.load(ARTIFACTS / m["tfidf"])
        if m["served"] in ("bge_finetuned", "ensemble"):
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                device = "cuda" if torch.cuda.is_available() else "cpu"
                path = ARTIFACTS / m["model_dir"]
                st["tok"] = AutoTokenizer.from_pretrained(path)
                st["bge"] = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
                st["device"] = device
            except Exception:  # noqa: BLE001 - weights absent or unreadable
                st.pop("tok", None)
                if "tfidf" not in st:
                    log.warning("job-level model weights not loadable at %s; using the regex fallback",
                                ARTIFACTS / m["model_dir"], exc_info=True)
                    _state = {}
                    return None
                log.warning("job-level BGE weights not loadable at %s; serving the TF-IDF model alone",
                            ARTIFACTS / m["model_dir"], exc_info=True)
                st["manifest"] = {**m, "served": "tfidf_lr"}
        _state = st
        return st


def predict_proba(items: Sequence[tuple[str, str]], batch: int = 32) -> np.ndarray | None:
    """[(title, description)] -> array [n, 6] of level probabilities, or None."""
    st = _load()
    if not st or not items:
        return None if not st else np.zeros((0, len(LABELS)))
    texts = [_text(t, d) for t, d in items]
    keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    out = np.zeros((len(texts), len(LABELS)))
    todo: list[int] = []
    with _cache_lock:
        for i, k in enumerate(keys):
            hit = _cache.get(k)
            if hit is None:
                todo.append(i)
            else:
                _cache.move_to_end(k)
                out[i] = hit
    if todo:
        fresh = _predict(st, [texts[i] for i in todo], batch)
        with _cache_lock:
            for i, row in zip(todo, fresh):
                out[i] = row
                _cache[keys[i]] = row
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
    return out


def _predict(st: dict, texts: list[str], batch: int) -> np.ndarray:
    m = st["manifest"]
    parts = []
    if "bge" in st:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = st["tok"](texts[i:i + batch], truncation=True, max_length=m["max_len"], padding=True,
                                return_tensors="pt").to(st["device"])
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=st["device"] == "cuda"):
                    logits = st["bge"](**enc).logits.float()
                out.append(torch.softmax(logits, -1).cpu().numpy())
        parts.append(("bge", np.concatenate(out)))
    if "tfidf" in st:
        parts.append(("tfidf", st["tfidf"].predict_proba(texts)))
    probs = dict(parts)
    if m["served"] == "ensemble":
        w = float(m["ensemble_bge_weight"])
        return w * probs["bge"] + (1 - w) * probs["tfidf"]
    return probs["bge"] if m["served"] == "bge_finetuned" else probs["tfidf"]


def predict_one(title: str, description: str) -> list[float] | None:
    p = predict_proba([(title, description)])
    return None if p is None else [float(v) for v in p[0]]


# Proficiency the role expects, by level (same mapping the experience prior uses)
LEVEL_TO_PROFICIENCY = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 3}

"""Load the ranking models in the background when the server starts.

The job-level classifier (fine-tuned BGE + TF-IDF) takes about a minute to
load on CPU; loading it on the first feed request would exceed the client's
timeout. Loaders are cached and locked, so a request that arrives during the
warm-up simply waits for the same load instead of starting a second one.
"""

from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)


def _run() -> None:
    from app.services import job_level
    from app.services.cross_encoder import get_cross_encoder
    from app.services.ranking import conjoint, external

    steps = (
        ("conjoint preferences", conjoint.available),
        ("criteria ranker", external.available),
        ("job-level classifier", lambda: job_level.predict_proba([("Software Engineer", "warm-up")]) is not None),
        ("cross-encoder", lambda: get_cross_encoder().score_pairs([("warm-up", "warm-up")]).size == 1),
    )
    for name, fn in steps:
        t = time.perf_counter()
        try:
            ok = fn()
            log.info("warm-up: %s %s in %.1fs", name, "ready" if ok else "not installed", time.perf_counter() - t)
        except Exception:  # never take the server down over a warm-up
            log.exception("warm-up: %s failed", name)


def start() -> threading.Thread:
    th = threading.Thread(target=_run, name="ranking-warmup", daemon=True)
    th.start()
    return th

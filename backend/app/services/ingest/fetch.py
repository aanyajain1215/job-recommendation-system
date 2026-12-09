"""Stage 1 — landing fetchers (plan §20.1).

Providers: Adzuna is primary (needs ADZUNA_APP_ID/KEY), Arbeitnow / Remotive
/ Jobicy are keyless supplements (LinkedIn excluded by policy, §2).  Every
adapter normalises to one raw posting dict:

    source, external_id, title, description, company, location,
    salary_min, salary_max, currency, url, posted_at, is_remote

HTTP via stdlib urllib (no extra dependency), polite delay between requests,
resumable per-run landings (already-landed ids are skipped).  Network
failures never raise out of `fetch_all` — they land in the returned error
map so the orchestrator can fall back to the offline golden corpus.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path

from app.core.config import get_settings
from app.core.resilience import circuit_breaker

log = logging.getLogger(__name__)

USER_AGENT = "JobRecIngest/1.0 (+https://localhost; career-intelligence-demo)"

PROVIDERS = ("adzuna", "arbeitnow", "remotive", "jobicy")


def provider_names() -> tuple[str, ...]:
    return PROVIDERS


class ProviderClientError(RuntimeError):
    """The provider rejected THIS request (4xx other than 429): bad parameter,
    bad credentials. Retrying cannot help, and it says nothing about the
    provider's health, so it never counts toward the circuit breaker."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class ProviderUnavailable(RuntimeError):
    """Transient failure (timeout, connection error, 429, 5xx) after retries,
    or the circuit is open."""


def _is_transient(exc: BaseException) -> bool:
    import socket
    import urllib.error

    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError))


def _get_json(url: str, params: dict | None = None, timeout: float = 20, *, attempts: int = 3,
              deadline: float | None = None) -> dict:
    """GET JSON with retries for TRANSIENT failures only.

    * 4xx (except 429) raises ProviderClientError at once: no retry, no breaker
      count (one bad `where` must not shut the provider off for every user).
    * transient errors retry with backoff while time remains before `deadline`
      (monotonic seconds); each try gets at most the remaining time.
    * the per-host circuit breaker opens only on transient failures.
    """
    import urllib.error

    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    host = urllib.parse.urlparse(url).netloc or "external"
    key = f"http:{host}"
    if not circuit_breaker.allow(key):
        raise ProviderUnavailable(f"circuit_open:{key}")
    last: BaseException | None = None
    for i in range(max(1, attempts)):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0.2:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=min(timeout, remaining) if remaining else timeout) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
            circuit_breaker.record_success(key)
            return data
        except urllib.error.HTTPError as exc:
            if not _is_transient(exc):
                body = ""
                try:
                    body = exc.read().decode("utf-8", "replace")[:200]
                except Exception:  # noqa: BLE001
                    pass
                raise ProviderClientError(exc.code, body or str(exc.reason)) from exc
            last = exc
        except json.JSONDecodeError as exc:  # garbage body: treat as transient
            last = exc
        except Exception as exc:  # noqa: BLE001
            if not _is_transient(exc):
                raise
            last = exc
        if i < attempts - 1:
            pause = min(3.0, 0.4 * (2 ** i))
            if deadline is not None:
                pause = min(pause, max(0.0, deadline - time.monotonic() - 0.5))
            time.sleep(pause)
    circuit_breaker.record_failure(key)
    raise ProviderUnavailable(f"{host}: {last or 'deadline reached'}") from last


# ---------------------------------------------------------------------------
# Provider adapters → raw posting dict
# ---------------------------------------------------------------------------

# Adzuna's own job-type filters (query parameters with value 1)
ADZUNA_CONTRACT_FILTERS = {"full_time": "full_time", "part_time": "part_time", "contract": "contract",
                           "permanent": "permanent"}


def fetch_adzuna_search(
    query: str,
    page: int = 1,
    *,
    results_per_page: int = 25,
    where: str | None = None,
    sort_by: str | None = None,
    full_time: int | None = None,
    timeout: float | None = None,
    country: str | None = None,
    job_type: str | None = None,
    salary_min: int | None = None,
    max_days_old: int | None = None,
    what_or: str | None = None,
    deadline: float | None = None,
    attempts: int = 3,
) -> tuple[list[dict], int]:
    """Live Adzuna search → (raw postings, total match count).

    `country` picks the national index (default: settings.adzuna_country);
    currency and the posting link follow it. `where` is Adzuna's location
    filter, `sort_by` its ordering ("date" | "salary" | None = best match),
    `job_type` one of full_time | part_time | contract | permanent,
    `salary_min` in the country's currency. Raises ProviderClientError /
    ProviderUnavailable; callers degrade to platform-only and say so.
    """
    from app.services.ingest import adzuna_geo

    settings = get_settings()
    if not (settings.adzuna_app_id and settings.adzuna_app_key):
        raise ProviderUnavailable("ADZUNA_APP_ID/ADZUNA_APP_KEY not configured")
    country = (country or settings.adzuna_country or "in").lower()
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params: dict = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "content-type": "application/json",
        "results_per_page": results_per_page,
    }
    if query and query.strip():
        params["what"] = query
    if what_or and what_or.strip():
        params["what_or"] = what_or  # any of these words (Adzuna ORs them)
    if full_time is not None:
        params["full_time"] = full_time
    if job_type in ADZUNA_CONTRACT_FILTERS:
        params[ADZUNA_CONTRACT_FILTERS[job_type]] = 1
    if where:
        params["where"] = where
    if sort_by:
        params["sort_by"] = sort_by
    if salary_min:
        params["salary_min"] = int(salary_min)
    if max_days_old:
        params["max_days_old"] = int(max_days_old)
    data = _get_json(
        url,
        params,
        timeout=timeout if timeout is not None else settings.ingest_http_timeout,
        attempts=attempts,
        deadline=deadline,
    )
    out: list[dict] = []
    for row in data.get("results", []):
        company = row.get("company") or {}
        location = row.get("location") or {}
        category = row.get("category") or {}
        out.append(
            {
                "source": "adzuna",
                "external_id": str(row.get("id") or ""),
                "title": row.get("title") or "",
                "description": row.get("description") or "",
                "company": company.get("display_name") or "Unknown",
                "location": location.get("display_name") or "",
                "salary_min": row.get("salary_min"),
                "salary_max": row.get("salary_max"),
                # Adzuna reports salaries in the currency of the national index searched
                "currency": adzuna_geo.currency(country),
                "country": country,
                # Stable details page, NOT redirect_url: the API's redirect_url is
                # an /land/ad/ link carrying a signed `se=` token (session/IP-bound,
                # rots to 403 in a different browser). /details/<id> is permalink-stable.
                "url": adzuna_geo.details_url(country, str(row.get("id") or "")),
                "posted_at": row.get("created") or "",
                "is_remote": "remote" in ((row.get("title") or "") + (location.get("display_name") or "")).lower(),
                "contract_type": row.get("contract_type"),      # permanent | contract | None
                "contract_time": row.get("contract_time"),      # full_time | part_time | None
                "salary_is_predicted": str(row.get("salary_is_predicted") or "0") == "1",
                "category": category.get("label"),
            }
        )
    return out, int(data.get("count") or 0)


def fetch_adzuna(query: str, page: int = 1) -> list[dict]:
    # Pipeline landing keeps its historical behaviour: full-time only, no
    # location filter, best-match ordering (plan §20.1).
    postings, _total = fetch_adzuna_search(query, page, full_time=1)
    return postings


def fetch_arbeitnow(query: str, page: int = 1) -> list[dict]:
    data = _get_json("https://www.arbeitnow.com/api/job-api", {"page": page})
    rows = data.get("data") or data.get("jobs") or []
    out: list[dict] = []
    q = (query or "").strip().lower()
    tokens = [t for t in q.split() if len(t) > 2]
    for row in rows:
        title = row.get("title") or ""
        description = row.get("description") or row.get("content") or ""
        hay = f"{title} {description}".lower()
        # soft filter: keep if any query token matches, but don't drop everything on miss
        if tokens and not any(tok in hay for tok in tokens):
            continue
        out.append(
            {
                "source": "arbeitnow",
                "external_id": str(row.get("slug") or row.get("url") or title)[:120],
                "title": title,
                "description": description,
                "company": row.get("company_name") or row.get("company") or "Unknown",
                "location": row.get("location") or "",
                "salary_min": None,
                "salary_max": None,
                "currency": None,
                "url": row.get("url") or "",
                "posted_at": str(row.get("posted_at_utc") or row.get("posted_at") or row.get("created_at") or ""),
                "is_remote": bool(row.get("remote")) or "remote" in (row.get("location") or "").lower(),
            }
        )
    # if strict token filter removed all rows, return unfiltered normalized rows
    if not out and rows and tokens:
        for row in rows:
            title = row.get("title") or ""
            description = row.get("description") or row.get("content") or ""
            out.append({
                "source": "arbeitnow",
                "external_id": str(row.get("slug") or row.get("url") or title)[:120],
                "title": title,
                "description": description,
                "company": row.get("company_name") or row.get("company") or "Unknown",
                "location": row.get("location") or "",
                "salary_min": None, "salary_max": None, "currency": None,
                "url": row.get("url") or "",
                "posted_at": str(row.get("posted_at_utc") or row.get("posted_at") or ""),
                "is_remote": bool(row.get("remote")) or "remote" in (row.get("location") or "").lower(),
            })
    return out


def fetch_remotive(query: str, page: int = 1) -> list[dict]:
    params: dict = {"limit": 50}
    if query:
        params["search"] = query
    data = _get_json("https://remotive.com/api/remote-jobs", params)
    out: list[dict] = []
    for row in data.get("remote_jobs", []):
        salary_text = row.get("salary") or ""
        out.append(
            {
                "source": "remotive",
                "external_id": str(row.get("id") or ""),
                "title": row.get("title") or "",
                "description": row.get("description") or "",
                "company": row.get("company_name") or "Unknown",
                "location": row.get("candidate_required_location") or "Remote",
                "salary_min": None,          # salary is free text → parsed at stage 3
                "salary_max": None,
                "currency": None,
                "salary_text": salary_text,
                "url": row.get("url") or "",
                "posted_at": row.get("publication_date") or "",
                "is_remote": True,
            }
        )
    return out


def fetch_jobicy(query: str, page: int = 1) -> list[dict]:
    params: dict = {"count": 20}
    if query:
        params["tag"] = query.split()[0]
    data = _get_json("https://jobicy.com/api/v2/remote-jobs", params)
    out: list[dict] = []
    for row in data.get("jobs", []):
        description = row.get("jobDesc") or row.get("jobExcerpt") or row.get("job_description") or ""
        out.append(
            {
                "source": "jobicy",
                "external_id": str(row.get("id") or row.get("url") or ""),
                "title": row.get("jobTitle") or "",
                "description": description,
                "company": row.get("companyName") or "Unknown",
                "location": row.get("jobGeo") or row.get("jobCity") or "Remote",
                "salary_min": row.get("annualSalaryMin"),
                "salary_max": row.get("annualSalaryMax"),
                "currency": "USD" if row.get("annualSalaryMin") else None,
                "url": row.get("url") or "",
                "posted_at": row.get("pubDate") or "",
                "is_remote": True,
            }
        )
    return out


_FETCHERS = {
    "adzuna": fetch_adzuna,
    "arbeitnow": fetch_arbeitnow,
    "remotive": fetch_remotive,
    "jobicy": fetch_jobicy,
}


# ---------------------------------------------------------------------------
# Landing files (immutable per run)
# ---------------------------------------------------------------------------

def write_landing(dest: Path, source: str, postings: list[dict]) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{source}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for posting in postings:
            fh.write(json.dumps(posting, ensure_ascii=False) + "\n")
    return path


def read_landing(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fetch_all(
    query: str,
    providers: tuple[str, ...] | None = None,
    *,
    max_per_provider: int = 75,
    pages: int = 3,
) -> tuple[list[dict], dict[str, str]]:
    """Land from every requested provider. Returns (postings, errors).

    Never raises: a failing provider is recorded in `errors` and skipped.
    """
    settings = get_settings()
    chosen = providers or PROVIDERS
    landed: list[dict] = []
    errors: dict[str, str] = {}

    for name in chosen:
        fetcher = _FETCHERS.get(name)
        if fetcher is None:
            errors[name] = "unknown provider"
            continue
        try:
            provider_rows: list[dict] = []
            seen: set[str] = set()
            for page in range(1, pages + 1):
                batch = fetcher(query, page)
                if not batch:
                    break
                fresh = [r for r in batch if r.get("external_id") not in seen]
                if not fresh:
                    break  # keyless feeds often ignore paging — stop on repeat
                for r in fresh:
                    seen.add(r.get("external_id") or "")
                provider_rows.extend(fresh)
                if len(provider_rows) >= max_per_provider:
                    break
                if settings.ingest_delay_seconds:
                    time.sleep(settings.ingest_delay_seconds)
            landed.extend(provider_rows[:max_per_provider])
        except Exception as exc:  # noqa: BLE001 - provider isolation by design
            log.info("provider %s failed: %s", name, exc)
            errors[name] = str(exc)

    return landed, errors

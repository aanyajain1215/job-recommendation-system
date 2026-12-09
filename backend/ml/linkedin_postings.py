"""LinkedIn Job Postings 2023-24 (OpenML 45952, CC BY-SA) — loader + cache.

Source: https://www.openml.org/d/45952 (mirror of Kaggle
arshkon/linkedin-job-postings, Arsh Koneru & Zoey Yu Zou).  ~124k postings,
`formatted_experience_level` set by the poster for ~95k of them.

Used for
* component 2 — the job-level classifier (text -> Internship / Entry level /
  Associate / Mid-Senior level / Director / Executive);
* component 5 — the experience -> proficiency prior (years required by a
  posting vs its level).

The 522 MB ARFF is parsed once (liac-arff handles ARFF escapes such as \\n
and \\') into `postings.parquet`.  Years required are parsed with the app's
own `parse_years`, so training and serving extract identical values.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd

# app settings are imported for the shared parser only; no DB is touched
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://unused:unused@localhost:1/unused")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "external" / "linkedin_postings"
ARFF_PATH = DATA_DIR / "Linkedin_Job_Postings.arff"
CACHE = DATA_DIR / "postings.parquet"

LEVELS = ("Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive")
KEEP = (
    "job_id", "company_name", "company_id", "title", "description", "location",
    "formatted_experience_level", "formatted_work_type", "remote_allowed",
    "min_salary", "max_salary", "med_salary", "pay_period", "currency", "skills_desc",
)


def _parse_arff() -> pd.DataFrame:
    import arff  # liac-arff

    with ARFF_PATH.open(encoding="utf-8") as fh:
        decoder = arff.ArffDecoder()
        data = decoder.decode(fh, encode_nominal=False, return_type=arff.DENSE_GEN)
        names = [a[0] for a in data["attributes"]]
        idx = [names.index(k) for k in KEEP]
        rows = ([row[i] for i in idx] for row in data["data"])
        return pd.DataFrame(rows, columns=list(KEEP))


def load(refresh: bool = False, columns: list[str] | None = None) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        return pd.read_parquet(CACHE, columns=columns)
    from app.services.ingest.parse import parse_years  # same parser as serving

    df = _parse_arff()
    df["formatted_experience_level"] = df["formatted_experience_level"].where(
        df["formatted_experience_level"].isin(LEVELS)
    )
    for col in ("title", "description", "skills_desc", "company_name", "location"):
        df[col] = df[col].fillna("").astype(str)
    df["years_required"] = df["description"].map(parse_years)
    # exact-duplicate postings (re-posted templates) share one text hash
    df["text_hash"] = (df["title"].str.lower().str.strip() + "||" + df["description"].str.lower().str.strip()).map(
        lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()
    )
    # group key for company-disjoint splits (postings with no company id are their own group)
    df["group"] = df["company_id"].map(lambda v: f"c{int(v)}" if pd.notna(v) else None)
    df["group"] = df["group"].fillna("j" + df["job_id"].astype(str))
    df.to_parquet(CACHE, index=False)
    return df


if __name__ == "__main__":
    d = load(refresh=True)
    print(d.shape)
    print(d["formatted_experience_level"].value_counts(dropna=False).to_string())
    print("years parsed:", int(d["years_required"].notna().sum()))
    print("unique texts:", d["text_hash"].nunique(), "groups:", d["group"].nunique())

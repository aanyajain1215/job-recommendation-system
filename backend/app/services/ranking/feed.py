"""AI Recommendations feed: strong matches only, native and Adzuna together.

Retrieval is unchanged (native: pgvector KNN ∪ full-text ∪ skill overlap with
RRF; Adzuna: the profile's role query, searched in every country among the
seeker's preferred locations). Ranking is the learned models only:

* native jobs   -> `native.suitability` = P(recruiter shortlists the
                   candidate), the same number the employer sees;
* Adzuna jobs   -> `external.rank_external` = P(fit) x P(apply).

Strong match:
  native:  P(shortlist) >= that of the job's reference candidate (every
           required skill verified at the required level, ordinary test
           result, no nice-to-haves, the user's own career stage);
  Adzuna:  P(fit) >= the validation-chosen cut-off and P(apply) >= 1/2.

Order: native strong matches, then Adzuna strong matches, each by score.
No exploration slot, no learned personalisation weights (M4 off).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from app.schemas.recommendation import ExplanationSchema, RecommendationFeedResponse, RecommendationItem

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models.job import Job
    from app.models.profile import Profile

log = logging.getLogger(__name__)

MAX_LIVE_LOCATIONS = 3
LIVE_PAGE_SIZE = 25
NATIVE_STRATEGY = "recruiter_conjoint"
EXTERNAL_STRATEGY = "criteria_ranker_x_seeker_conjoint"


# ---------------------------------------------------------------------------
# retrieval
# ---------------------------------------------------------------------------
def _live_locations(profile: "Profile") -> list[str | None]:
    """One search per Adzuna country among the preferred locations (the
    profile location when none are set): the first preferred place in each
    country is searched; the location score then ranks the rest."""
    from app.services.ingest import adzuna_geo

    places = [p for p in (profile.preferred_locations or []) if p and p.strip()]
    if not places:
        return [profile.location or None]
    seen: set[str] = set()
    out: list[str | None] = []
    for place in places:
        r = adzuna_geo.route(place)
        key = r.country if r.matched else place.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(place)
    return out[:MAX_LIVE_LOCATIONS]


def live_postings(profile: "Profile") -> tuple[list[dict], str, str | None]:
    """(postings, live_status, message). Never raises."""
    from app.services import live_jobs

    query = live_jobs.profile_live_query(profile)
    if not query:
        return [], "skipped", "Add a target role, headline or skills to get live job matches."
    locations = _live_locations(profile)
    with ThreadPoolExecutor(max_workers=len(locations)) as pool:
        results = list(pool.map(
            lambda loc: live_jobs.search_postings(query, location=loc, page=1, page_size=LIVE_PAGE_SIZE),
            locations))
    postings, seen = [], set()
    for r in results:
        for p in r.postings:
            if p.get("external_id") in seen or not live_jobs.is_in_domain(p):
                continue
            seen.add(p.get("external_id"))
            postings.append(p)
    statuses = [r.status for r in results]
    if postings or "ok" in statuses:
        return postings, "ok", None
    worst = next((r for r in results if r.status in ("unavailable", "rejected", "not_configured")), results[0])
    return [], worst.status, worst.message


# ---------------------------------------------------------------------------
# items
# ---------------------------------------------------------------------------
def _native_item(job: "Job", s) -> RecommendationItem:
    from app.services.recommender import ContentRecommender, _job_family_name

    skill_rows = s.verified_skills + s.unverified_skills + s.missing_skills
    required = [r for r in skill_rows if r.required]
    have = [r for r in required if r.has_skill]
    skill_pct = 100.0 * len(have) / len(required) if required else 100.0
    strengths = [f"{r.skill}: verified {r.verified_level} (needs {r.required_level})"
                 for r in s.verified_skills if r.category in ("verified_above", "verified_at")]
    concerns = [f"{r.skill}: not on your profile" for r in s.missing_skills if r.required]
    concerns += [f"{r.skill}: verified {r.verified_level}, role needs {r.required_level}"
                 for r in s.verified_skills if r.category == "verified_below"]
    unverified = [r.skill for r in s.unverified_skills if r.required]
    if unverified:
        concerns.append("Not yet verified: " + ", ".join(unverified))
    contributions = {f"skill:{r.skill}": r.contribution for r in skill_rows}
    contributions["career_stage"] = s.stage_contribution
    explanation = ExplanationSchema(
        summary=f"{s.score:.0f}% chance a recruiter shortlists you for this role, from your verified "
                f"and experience-based skill levels against the levels it requires. The bar for a strong "
                f"match here is {100 * (s.reference_p_shortlist or 0):.0f}%: every required skill "
                f"verified at the required level.",
        components={"p_shortlist": s.p_shortlist},
        contributions=contributions, strengths=strengths[:5], concerns=concerns[:5],
        recommended_action=("Verify " + unverified[0] + " to strengthen this match") if unverified else "",
    )
    return RecommendationItem(
        job=ContentRecommender._job_detail(job, s.score),
        match_score=s.score, skill_match_score=round(skill_pct, 1), content_similarity_score=None,
        matched_skills=[r.skill for r in skill_rows if r.has_skill],
        missing_skills=[r.skill for r in s.missing_skills if r.required],
        match_reasons=strengths[:3], explanation=explanation, match_tier="strong",
        family=_job_family_name(job), strategy=NATIVE_STRATEGY, model_version="conjoint_preferences_v1",
        propensity=1.0, bandit=None, source_group="native", ranking=s.as_dict(),
    )


_CRITERION_LABEL = {
    "skills": "Skills", "resume_text_fit": "Resume-job text fit", "education": "Education",
    "experience": "Experience", "graduation_year": "Graduation year", "career_stage_fit": "Career stage",
    "eligibility_gate": "Eligibility", "interaction": "Combined effects",
}


def _external_item(job: "Job", e) -> RecommendationItem:
    from app.services.recommender import ContentRecommender, _job_family_name

    n_req = len(e.matched_skills) + len(e.missing_skills)
    skill_pct = 100.0 * len(e.matched_skills) / n_req if n_req else 100.0
    ordered = sorted(e.fit_by_criterion.items(), key=lambda kv: kv[1], reverse=True)
    strengths = [_CRITERION_LABEL.get(k, k) for k, v in ordered if v > 0.1][:4]
    concerns = [_CRITERION_LABEL.get(k, k) for k, v in reversed(ordered) if v < -0.1][:3]
    if e.missing_skills:
        concerns.append("Missing: " + ", ".join(e.missing_skills[:4]))
    explanation = ExplanationSchema(
        summary=(f"Fit {100 * e.p_fit:.0f}% on your skills, resume, education, experience and graduation year; "
                 + (f"{100 * e.p_apply:.0f}% likely to suit your location, salary, work-mode and job-type "
                    f"preferences." if e.p_apply is not None else "preferences not applied.")),
        components={"p_fit": e.p_fit, **({"p_apply": e.p_apply} if e.p_apply is not None else {})},
        contributions={**{f"fit:{k}": v for k, v in e.fit_by_criterion.items()},
                       **{f"pref:{k}": v for k, v in e.preference_terms.items()}},
        strengths=strengths, concerns=concerns[:4] + e.notes,
    )
    return RecommendationItem(
        job=ContentRecommender._job_detail(job, e.match),
        match_score=e.match, skill_match_score=round(skill_pct, 1),
        content_similarity_score=None if e.text_fit is None else round(100 * e.text_fit, 1),
        matched_skills=e.matched_skills, missing_skills=e.missing_skills,
        match_reasons=[f"Strong on {s.lower()}" for s in strengths[:3]], explanation=explanation,
        match_tier="strong", family=_job_family_name(job), strategy=EXTERNAL_STRATEGY,
        model_version=_fit_version(), propensity=1.0, bandit=None, source_group="adzuna",
        ranking=e.as_dict(),
    )


# ---------------------------------------------------------------------------
# feed
# ---------------------------------------------------------------------------
def _fit_version() -> str:
    from app.services.ranking import external

    meta = external.served_meta()
    return (meta or {}).get("version") or "criteria_ranker"


def build(db: "Session", profile: "Profile", limit: int) -> RecommendationFeedResponse:
    from app.services import job_level, live_jobs
    from app.services.ranking import conjoint, external, native
    from app.services.recommender import ContentRecommender, generate_candidates

    completeness = ContentRecommender.compute_profile_completeness(profile)
    has_basis = bool(profile.skills) or bool((profile.raw_resume_text or "").strip())
    if not has_basis:
        return RecommendationFeedResponse(
            items=[], total=0, profile_completeness_score=completeness, recommendation_type="cold_start",
            recommendation_strategy="none", strategy="none",
            personalization_note="Add skills or upload a resume to get recommendations.")

    # native: same suitability the employer sees
    native_items: list[RecommendationItem] = []
    jobs = generate_candidates(db, profile, limit)
    if jobs and conjoint.available():
        needs_level = [j for j in jobs if any(js.required_proficiency is None for js in (j.skills or []))]
        probs = job_level.predict_proba([(j.title, j.description or "") for j in needs_level]) if needs_level else None
        level_of = {j.id: [float(v) for v in probs[i]] for i, j in enumerate(needs_level)} if probs is not None else {}
        assessments = native.load_assessments(db, [profile])
        for job in jobs:
            s = native.suitability(db, profile, job, job_level_probs=level_of.get(job.id), assessments=assessments)
            if s is not None and s.strong:
                native_items.append(_native_item(job, s))
    native_items.sort(key=lambda it: (-it.match_score, str(it.job.id)))

    # Adzuna: criteria fit x preference
    ext_items: list[RecommendationItem] = []
    postings, live_status, live_message = live_postings(profile)
    if postings and not external.available():
        live_status, live_message = "unavailable", "The external-job ranking model is not installed."
    elif postings:
        for e in external.rank_external(db, profile, postings):
            if e.strong:
                ext_items.append(_external_item(live_jobs.transient_job(db, postings[e.index]), e))
    ext_items.sort(key=lambda it: (-it.match_score, str(it.job.id)))

    items = (native_items + ext_items)[:limit]
    notes = []
    prov = conjoint.provenance()
    if prov and "synthetic" in prov.lower():
        notes.append("Preference and shortlist estimates use a conjoint model fitted on SYNTHETIC survey "
                     "responses until the real survey is collected.")
    if live_message:
        notes.append(live_message)
    return RecommendationFeedResponse(
        items=items, total=len(native_items) + len(ext_items), profile_completeness_score=completeness,
        recommendation_type="content_based", recommendation_strategy="strong_matches_only",
        strategy="learned", model_version=f"{_fit_version()}+conjoint_preferences_v1",
        personalization_note=" ".join(notes) or None,
        native_count=len(native_items), external_count=len(ext_items), live_status=live_status,
    )

"""Unit tests for the learned ranking / assessment stack (no database).

Covers: IRT scoring and fusion, the verified-level decision rules, Adzuna
country routing and error classification, the admin multiplier config, the
conjoint serving mechanics, recruiter suitability (ordering + candidate /
employer identity) and the external preference features.
"""

from __future__ import annotations

import io
import json
import urllib.error
from types import SimpleNamespace

import numpy as np
import pytest

from app.models.enums import EmploymentType, ExperienceLevel, ProficiencyLevel
from app.services import irt

P = ProficiencyLevel

# A plausible fitted parameter set (ordered levels, sum-to-zero type effects).
PARAMS = irt.IrtParams(
    b_level=[-1.5, -0.3, 0.9, 2.1],
    g_type={"basics": -0.4, "output": 0.0, "tricky": 0.3, "scenario": 0.1},
    a_type={"basics": 1.1, "output": 1.3, "tricky": 1.0, "scenario": 1.2},
    version="test",
)


def _answers(level: int, n_correct: int, n: int = 8) -> list[irt.Response]:
    types = [irt.TYPES[i % len(irt.TYPES)] for i in range(n)]
    return [irt.Response(level, t, i < n_correct) for i, t in enumerate(types)]


# ---------------------------------------------------------------------------
# IRT
# ---------------------------------------------------------------------------
def test_pass_mark_rule_without_fitted_parameters():
    assert irt.score_attempt(_answers(2, 5), 2).passed
    assert not irt.score_attempt(_answers(2, 4), 2).passed
    r = irt.score_attempt(_answers(2, 6), 2)
    assert r.method == "pass_mark" and r.proficiency_score == 75.0


def test_thresholds_are_ordered_and_expected_accuracy_is_the_pass_mark():
    tau = irt.thresholds(PARAMS)
    assert tau == sorted(tau)
    for lvl, t in enumerate(tau, start=1):
        assert abs(float(irt.expected_fraction(t, lvl, PARAMS)) - irt.PASS_MARK / irt.QUESTIONS_PER_TEST) < 1e-3


def test_irt_attempt_is_monotone_in_correct_answers():
    scores = [irt.score_attempt(_answers(3, k), 3, PARAMS) for k in range(9)]
    thetas = [s.theta for s in scores]
    assert thetas == sorted(thetas)
    assert [s.proficiency_score for s in scores] == sorted(s.proficiency_score for s in scores)
    passed = [s.passed for s in scores]
    assert passed[-1] and not passed[0]
    assert passed == sorted(passed)          # once passing, more correct answers never fail


def test_fusion_moves_experience_prior_toward_the_answers():
    prior = [0.7, 0.2, 0.08, 0.02]           # little experience
    strong = irt.fuse(prior, _answers(3, 8), PARAMS)
    weak = irt.fuse(prior, _answers(3, 1), PARAMS)
    assert abs(sum(strong.level_probs) - 1) < 1e-6
    assert strong.p_at_least[2] > weak.p_at_least[2]
    assert strong.p_at_least[2] > sum(prior[2:])  # 8/8 at advanced lifts P(>= advanced)


# ---------------------------------------------------------------------------
# verified-level rules
# ---------------------------------------------------------------------------
def _result(passed: bool, tested: int) -> irt.AttemptResult:
    return irt.AttemptResult(tested, 6 if passed else 3, 8, passed, float("nan"), float("nan"),
                             75.0 if passed else 37.5, "pass_mark")


def test_pass_above_current_upgrades():
    from app.services.assessment import decide

    o = decide(P.INTERMEDIATE, 0, 3, _result(True, 3), None, "SQL")
    assert o.level == P.ADVANCED and o.change == "up"


def test_failed_harder_test_keeps_the_lower_verified_level():
    from app.services.assessment import decide

    o = decide(P.INTERMEDIATE, 0, 3, _result(False, 3), None, "SQL")
    assert o.level == P.INTERMEDIATE and o.change == "kept" and o.failed_attempts == 0


def test_same_level_failure_warns_once_then_updates():
    from app.services.assessment import decide

    first = decide(P.ADVANCED, 0, 3, _result(False, 3), None, "SQL")
    assert first.level == P.ADVANCED and first.change == "warning" and first.failed_attempts == 1
    second = decide(P.ADVANCED, first.failed_attempts, 3, _result(False, 3), None, "SQL")
    assert second.change == "down" and second.level is None and second.failed_attempts == 0
    assert "Second test in a row" in second.note


def test_first_attempt_outcomes():
    from app.services.assessment import decide

    assert decide(None, 0, 2, _result(True, 2), None).level == P.INTERMEDIATE
    none = decide(None, 0, 2, _result(False, 2), None)
    assert none.level is None and none.change == "none"


def test_irt_failure_can_still_support_a_lower_level():
    from app.services.assessment import decide

    # 4/8 at expert: below the expert standard, above the advanced one under PARAMS?
    r = irt.score_attempt(_answers(4, 4), 4, PARAMS)
    assert not r.passed
    o = decide(None, 0, 4, r, PARAMS)
    tau = irt.thresholds(PARAMS)
    expected = max((lvl for lvl in range(1, 4) if r.theta >= tau[lvl - 1]), default=None)
    assert (o.level is None) == (expected is None)
    if expected:
        assert o.level == [P.BEGINNER, P.INTERMEDIATE, P.ADVANCED][expected - 1]


# ---------------------------------------------------------------------------
# Adzuna
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("place,country,where", [
    ("Berlin, Germany", "de", "Berlin"),
    ("Germany", "de", None),
    ("Bengaluru", "in", "Bengaluru"),
    ("London, UK", "gb", "London"),
    ("Remote", "in", None),
])
def test_location_routes_to_the_adzuna_country(place, country, where):
    from app.services.ingest import adzuna_geo

    r = adzuna_geo.route(place)
    assert r.country == country
    assert r.where == where


def test_currency_follows_country():
    from app.services.ingest import adzuna_geo

    assert adzuna_geo.currency("gb") == "GBP"
    assert adzuna_geo.currency("in") == "INR"
    assert adzuna_geo.currency("de") == "EUR"


def test_client_errors_are_not_retried_and_do_not_trip_the_breaker(monkeypatch):
    from app.services.ingest import fetch

    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad where"}'))

    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_urlopen)
    recorded = []
    monkeypatch.setattr(fetch.circuit_breaker, "record_failure", lambda key: recorded.append(key))
    monkeypatch.setattr(fetch.circuit_breaker, "allow", lambda key: True)
    with pytest.raises(fetch.ProviderClientError) as exc:
        fetch._get_json("https://api.adzuna.com/v1/api/jobs/in/search/1", {"what": "x"}, attempts=3)
    assert exc.value.status == 400
    assert len(calls) == 1 and recorded == []


def test_transient_errors_are_retried(monkeypatch):
    from app.services.ingest import fetch

    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"results": []}).encode()

    def flaky(req, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b""))
        return Resp()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(fetch.circuit_breaker, "allow", lambda key: True)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    assert fetch._get_json("https://api.adzuna.com/x", attempts=3) == {"results": []}
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# admin config
# ---------------------------------------------------------------------------
def test_config_defaults_are_the_learned_model():
    from app.services.ranking import config

    c = config.validate({})
    assert set(c["fit_multipliers"].values()) == {1.0}
    assert set(c["preference_multipliers"].values()) == {1.0}
    assert c["strong_fit_threshold"] is None


@pytest.mark.parametrize("bad", [
    {"fit_multipliers": {"company_size": 2}},          # not an agreed criterion
    {"preference_multipliers": {"salary": 4}},          # above the cap
    {"fit_multipliers": {"skills": -1}},
    {"strong_fit_threshold": 1.5},
    {"weights": {}},                                    # unknown setting
])
def test_config_rejects_anything_outside_the_agreed_criteria(bad):
    from app.services.ranking import config

    with pytest.raises(ValueError):
        config.validate(bad)


def test_config_never_breaks_ranking_on_a_bad_stored_value():
    from app.services.ranking import config

    db = SimpleNamespace(get=lambda model, key: SimpleNamespace(value={"fit_multipliers": {"x": 1}}))
    assert config.get(db) == config.validate({})


# ---------------------------------------------------------------------------
# conjoint serving
# ---------------------------------------------------------------------------
conjoint_needed = pytest.mark.skipif(
    not __import__("app.services.ranking.conjoint", fromlist=["x"]).available(),
    reason="conjoint artifact not present",
)


@conjoint_needed
def test_p_apply_is_a_probability_and_salary_is_clipped_to_the_design_range():
    from app.services.ranking import conjoint

    base = dict(location_match="preferred_city", work_mode="onsite", employment_type="full_time", stage="fresher")
    lo = conjoint.p_apply(conjoint.seeker_features(salary_log_ratio=np.log(0.8), **base))
    far_lo = conjoint.p_apply(conjoint.seeker_features(salary_log_ratio=np.log(0.2), **base))
    hi = conjoint.p_apply(conjoint.seeker_features(salary_log_ratio=np.log(1.4), **base))
    assert 0 < lo < 1 and 0 < hi < 1
    assert far_lo == pytest.approx(lo)       # no extrapolation beyond what respondents saw
    coef = conjoint._load()["parts"]["A"]["coefficients"]["salary_log"]
    assert (hi > lo) == (coef > 0)


@conjoint_needed
def test_conjoint_provenance_is_labelled_synthetic():
    from app.services.ranking import conjoint

    assert "synthetic" in (conjoint.provenance() or "").lower()


# ---------------------------------------------------------------------------
# recruiter suitability
# ---------------------------------------------------------------------------
def _skill(name, sid):
    return SimpleNamespace(name=name, id=sid)


def _job(skills, level=ExperienceLevel.ENTRY, etype=EmploymentType.FULL_TIME):
    return SimpleNamespace(
        id="job", title="Backend Developer", description="", employment_type=etype, experience_level=level,
        skills=[SimpleNamespace(skill=_skill(n, f"id:{n}"), skill_id=f"id:{n}", is_required=req,
                                required_proficiency=lvl)
                for n, req, lvl in skills],
    )


def _profile(rows, grad=None, years=None):
    return SimpleNamespace(
        id="p", graduation_year=grad, years_of_experience=years, work_experience=[], skills=[
            SimpleNamespace(skill=_skill(n, f"id:{n}"), skill_id=f"id:{n}", profile_id="p", experience_months=m,
                            years_of_experience=None, assessed_proficiency_level=v, verified_score=None,
                            verified_assessment_id=None)
            for n, m, v in rows
        ],
    )


@conjoint_needed
def test_suitability_orders_evidence_verified_over_experience_over_missing(monkeypatch):
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    job = _job([("Python", True, P.INTERMEDIATE)])
    verified = _profile([("Python", 24, P.INTERMEDIATE)])
    experienced = _profile([("Python", 24, None)])
    not_set = _profile([("Python", None, None)])
    missing = _profile([("Java", 24, None)])
    scores = [native.suitability(None, p, job).score for p in (verified, experienced, not_set, missing)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


@conjoint_needed
def test_verified_and_unverified_skills_are_reported_separately(monkeypatch):
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    job = _job([("Python", True, P.INTERMEDIATE), ("SQL", True, P.BEGINNER), ("Docker", True, P.BEGINNER)])
    prof = _profile([("Python", 30, P.ADVANCED), ("SQL", 6, None)])
    s = native.suitability(None, prof, job)
    assert [r.skill for r in s.verified_skills] == ["Python"]
    assert [r.skill for r in s.unverified_skills] == ["SQL"]
    assert [r.skill for r in s.missing_skills] == ["Docker"]
    assert s.verified_skills[0].category == "verified_above"


@conjoint_needed
def test_candidate_and_employer_get_the_identical_score(monkeypatch):
    """The feed, the job-detail gap view and the employer talent list all call
    native.suitability with the same inputs; it must be deterministic."""
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    job = _job([("Python", True, P.ADVANCED), ("SQL", False, P.BEGINNER)])
    prof = _profile([("Python", 18, None), ("SQL", 40, P.INTERMEDIATE)], grad=2023, years=1.5)
    a = native.suitability(None, prof, job).as_dict()
    b = native.suitability(None, prof, job).as_dict()
    assert a == b


@conjoint_needed
def test_lowering_the_required_level_never_lowers_a_candidates_score(monkeypatch):
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    prof = _profile([("Python", 20, None)])
    by_level = [native.suitability(None, prof, _job([("Python", True, lvl)])).score
                for lvl in (P.EXPERT, P.ADVANCED, P.INTERMEDIATE, P.BEGINNER)]
    assert by_level == sorted(by_level)


# strong match = at least the job's reference candidate: every required skill verified at
# exactly the required level, no nice-to-haves, the candidate's own career stage
_FULLSTACK = [("Next.js", True, P.INTERMEDIATE), ("React", True, P.INTERMEDIATE),
              ("FastAPI", True, P.INTERMEDIATE), ("Tailwind", False, P.INTERMEDIATE)]


@conjoint_needed
@pytest.mark.parametrize("rows, strong", [
    # all required verified at the level, nice-to-have missing -> exactly the bar -> strong
    ([("Next.js", 18, P.INTERMEDIATE), ("React", 18, P.INTERMEDIATE), ("FastAPI", 18, P.INTERMEDIATE)], True),
    # verified above the required level
    ([("Next.js", 40, P.ADVANCED), ("React", 40, P.ADVANCED), ("FastAPI", 40, P.ADVANCED)], True),
    # experience only, even plenty of it: verification is what meets the bar
    ([("Next.js", 60, None), ("React", 60, None), ("FastAPI", 60, None)], False),
    # one required skill verified a level below
    ([("Next.js", 18, P.INTERMEDIATE), ("React", 18, P.BEGINNER), ("FastAPI", 18, P.INTERMEDIATE)], False),
    # one required skill missing
    ([("Next.js", 18, P.INTERMEDIATE), ("React", 18, P.INTERMEDIATE)], False),
])
def test_strong_match_means_at_least_the_reference_candidate(monkeypatch, rows, strong):
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    s = native.suitability(None, _profile(rows), _job(_FULLSTACK))
    assert s.strong is strong
    assert s.as_dict()["strong"] is strong and 0 < s.as_dict()["reference_score"] < 100


@conjoint_needed
def test_reference_bar_is_set_per_job_and_ignores_career_stage_for_inclusion(monkeypatch):
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    rows = [("Next.js", 18, P.INTERMEDIATE), ("React", 18, P.INTERMEDIATE), ("FastAPI", 18, P.INTERMEDIATE)]
    mid = _job(_FULLSTACK, level=ExperienceLevel.MID)
    fresher = native.suitability(None, _profile(rows, grad=2026), mid)
    senior = native.suitability(None, _profile(rows, grad=2015, years=6), mid)
    # career stage moves the chance (and the bar) but not whether the match is strong
    assert fresher.strong and senior.strong
    assert senior.score > fresher.score
    assert senior.reference_p_shortlist != fresher.reference_p_shortlist
    # a job with only a nice-to-have list still has a bar; a job with no skills never counts as strong
    assert native.suitability(None, _profile(rows), _job([])).strong is False


@conjoint_needed
def test_a_nice_to_have_or_a_high_test_score_ranks_above_the_bar(monkeypatch):
    from app.services import irt as irt_mod
    from app.services.ranking import native

    monkeypatch.setattr(irt_mod, "load_params", lambda *a, **k: None)
    base = [("Next.js", 18, P.INTERMEDIATE), ("React", 18, P.INTERMEDIATE), ("FastAPI", 18, P.INTERMEDIATE)]
    at_bar = native.suitability(None, _profile(base), _job(_FULLSTACK))
    with_extra = native.suitability(None, _profile(base + [("Tailwind", 18, P.INTERMEDIATE)]), _job(_FULLSTACK))
    assert at_bar.score == pytest.approx(100 * at_bar.reference_p_shortlist, abs=0.05)
    assert with_extra.strong and with_extra.score > at_bar.score


# ---------------------------------------------------------------------------
# external preference features
# ---------------------------------------------------------------------------
def _cand(**kw):
    from app.services.ranking.external import Candidate

    base = dict(text="", skills=set(), years=None, graduation=None, degree=None, stage="fresher",
                location="Pune, Maharashtra", preferred_locations=["Bengaluru, Karnataka"], salary_min=None,
                salary_max=None, salary_currency="INR")
    base.update(kw)
    return Candidate(**base)


def test_location_match_uses_preferred_locations():
    from app.services.ranking.external import _location_match

    c = _cand()
    assert _location_match(c, {"location": "Bengaluru, Karnataka"}) == "preferred_city"
    assert _location_match(c, {"location": "Mysuru, Karnataka"}) == "same_state"
    assert _location_match(c, {"location": "Chennai, Tamil Nadu"}) == "other_state"
    assert _location_match(c, {"location": "Anywhere", "is_remote": True}) == "preferred_city"
    assert _location_match(_cand(location=None, preferred_locations=[]), {"location": "Delhi"}) is None


def test_salary_ratio_compares_in_one_currency():
    from app.services.ranking.external import _salary_log_ratio

    c = _cand(salary_min=800000, salary_max=1000000)
    same = _salary_log_ratio(c, {"salary_min": 800000, "salary_max": 1000000, "currency": "INR"})
    assert same == pytest.approx(0.0, abs=1e-9)
    assert _salary_log_ratio(c, {"salary_min": None, "salary_max": None, "currency": "INR"}) is None
    assert _salary_log_ratio(_cand(), {"salary_min": 10, "salary_max": 20, "currency": "INR"}) is None


def test_hybrid_is_detected_from_the_posting_text():
    from app.services.ranking.external import _work_mode

    assert _work_mode({"is_remote": True}) == "remote"
    assert _work_mode({"is_remote": False, "description": "Hybrid: 3 days in office"}) == "hybrid"
    assert _work_mode({"is_remote": False, "description": "On site"}) == "onsite"


def test_stored_external_job_scores_like_the_live_posting():
    """The gap page scores a stored Adzuna job through the same posting shape
    as the live feed, so both show the same preference inputs."""
    from app.services.ranking.external import posting_from_job, preference_features

    job = SimpleNamespace(title="Data Engineer", description="Hybrid role, 2 days in office.",
                          requirements="SQL, Python", location="Bengaluru, Karnataka", is_remote=False,
                          salary_min=800000, salary_max=1000000, salary_currency="INR",
                          employment_type=EmploymentType.FULL_TIME)
    posting = posting_from_job(job)
    assert posting["currency"] == "INR" and "SQL, Python" in posting["description"]
    live = {"title": job.title, "description": "Hybrid role, 2 days in office. SQL, Python",
            "location": job.location, "is_remote": False, "salary_min": 800000, "salary_max": 1000000,
            "currency": "INR", "employment_type": "full_time"}
    c = _cand(salary_min=800000, salary_max=1000000)
    mult = {k: 1.0 for k in ("location", "salary", "work_mode", "job_type")}
    assert preference_features(c, posting, mult) == preference_features(c, live, mult)


# ---------------------------------------------------------------------------
# served fit model (LightGBM v2, chosen on validation)
# ---------------------------------------------------------------------------
def _served_lgbm():
    from app.services.ranking import external

    if not (external.FIT2_JSON.exists() and external.FIT2_LGB.exists()):
        pytest.skip("criteria_ranker_v2 artifact not installed")
    external._fit_model.cache_clear()
    m = external._fit_model()
    assert type(m).__name__ == "_LgbmFitModel"   # v2 is preferred over the EG-NAM v1
    return m


def _feats(n=6):
    from app.services import criteria_features as cf

    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        out.append(cf.build(candidate_text="Python SQL data engineer, B.Tech 2021, 3 years", candidate_skills={"python", "sql"},
                            job_title="Data Engineer", job_text=f"Python SQL Spark, {i} years experience",
                            text_fit=float(rng.uniform(0.05, 0.95)), job_level_probs=None, candidate_years=3.0,
                            graduation=2021, candidate_degree=None, reference_year=2026))
    return out


def test_served_model_is_the_validation_winner_and_multiplier_one_is_the_raw_model():
    import json

    from app.services.ranking import external

    m = _served_lgbm()
    sel = json.loads((external.ARTIFACTS.parent / "reports" / m.meta["selection_report"]).read_text(encoding="utf-8"))
    best = max(sel["validation_ranking"], key=lambda r: r["ndcg@10"])
    assert sel["winner"] == best["model"] == "lightgbm_lambdarank_monotone"
    feats = _feats()
    p, terms = m.predict(feats, {})
    x = (np.asarray([f.vector() for f in feats]) - m.mu) / m.sd
    raw = m.booster.predict(x)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-(m.a * raw + m.b))), rtol=1e-9)
    assert np.all((p > 0) & (p < 1)) and terms.shape == (len(feats), len(m.names))


def test_zero_multiplier_removes_exactly_that_criterion():
    m = _served_lgbm()
    feats = _feats()
    p1, t1 = m.predict(feats, {})
    p0, t0 = m.predict(feats, {"resume_text_fit": 0.0})
    j = [i for i, n in enumerate(m.names) if m.term_criterion(n) == "resume_text_fit"]
    assert np.all(t0[:, j] == 0)
    others = [i for i in range(len(m.names)) if i not in j]
    np.testing.assert_allclose(t0[:, others], t1[:, others])
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    np.testing.assert_allclose((logit(p1) - logit(p0)) / m.a, t1[:, j].sum(1), atol=1e-6)


def test_text_fit_is_monotone_in_the_served_model():
    m = _served_lgbm()
    from app.services import criteria_features as cf

    base = dict(candidate_text="Python SQL", candidate_skills={"python"}, job_title="Data Engineer",
                job_text="Python SQL Spark", job_level_probs=None, candidate_years=2.0, graduation=2022,
                candidate_degree=None, reference_year=2026)
    p, _ = m.predict([cf.build(text_fit=t, **base) for t in np.linspace(0, 1, 11)], {})
    assert np.all(np.diff(p) >= -1e-12)


def test_job_level_falls_back_to_tfidf_when_bge_weights_are_missing(tmp_path, monkeypatch):
    """The fine-tuned weights are git-ignored: a fresh clone must still serve job levels."""
    from app.services import job_level

    real = json.loads(job_level.MANIFEST.read_text(encoding="utf-8"))
    if real.get("served") != "ensemble" or not (job_level.ARTIFACTS / real["tfidf"]).exists():
        pytest.skip("job-level ensemble artifact not installed")
    manifest = tmp_path / "job_level.json"
    manifest.write_text(json.dumps({**real, "model_dir": str(tmp_path / "no_weights_here")}), encoding="utf-8")
    monkeypatch.setattr(job_level, "MANIFEST", manifest)
    monkeypatch.setattr(job_level, "_state", None)
    monkeypatch.setattr(job_level, "_cache", type(job_level._cache)())
    probs = job_level.predict_proba([("Senior Backend Engineer", "8+ years building distributed systems.")])
    assert probs is not None and probs.shape == (1, len(job_level.LABELS))
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    assert job_level._state["manifest"]["served"] == "tfidf_lr" and "bge" not in job_level._state

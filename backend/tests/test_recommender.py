import json

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.db import SessionLocal
from app.models.job import Job
from app.models.profile import Profile
from app.models.skill import JobSkill, ProfileSkill
from app.models.user import User
from app.services.recommender import ContentRecommender


def test_content_recommender_service():
    print("\n--- 1. Testing ContentRecommender Service Logic ---")
    with SessionLocal() as db:
        user = db.scalar(
            select(User).where(User.email == "aanya.seeker@example.com")
        )
        assert user is not None, "Seeker user 'aanya.seeker@example.com' not found"

        profile = db.scalar(
            select(Profile)
            .where(Profile.user_id == user.id)
            .options(
                selectinload(Profile.skills).selectinload(ProfileSkill.skill)
            )
        )
        assert profile is not None, "Profile not found for seeker"

        skills = [ps.skill.name for ps in profile.skills if ps.skill]
        print(f"Candidate Profile: {profile.first_name} {profile.last_name}")
        print(f"Candidate Headline: {profile.headline}")
        print(f"Candidate Skills ({len(skills)}): {', '.join(skills)}")

        jobs = db.scalars(
            select(Job)
            # Seeded golden corpus only: these assertions test recommender
            # LOGIC on known inputs — never live-ingested composition
            # (test hygiene: no corpus-size dependence).
            .where(Job.source == "native")
            .options(
                selectinload(Job.company),
                selectinload(Job.skills).selectinload(JobSkill.skill),
                selectinload(Job.applications),
            )
        ).all()
        print(f"Total Jobs Available: {len(jobs)}")

        feed = ContentRecommender.recommend_jobs(profile=profile, jobs=jobs, limit=10)
        print(f"\nRecommendation Feed Generated: {len(feed.items)} items (completeness: {feed.profile_completeness_score}%)")
        print(f"Recommendation Type: {feed.recommendation_type}")

        for rank, item in enumerate(feed.items, 1):
            print(f"\n[Rank {rank}] {item.job.title} - Match: {item.match_score}% (Skill: {item.skill_match_score}%, TF-IDF: {item.content_similarity_score}%)")
            print(f"  Matched Skills: {item.matched_skills}")
            print(f"  Missing Skills: {item.missing_skills}")
            print(f"  Reasons: {item.match_reasons}")

        # Assertions
        assert len(feed.items) > 0
        top_job = feed.items[0]
        assert top_job.match_score > 60.0, f"Top match score {top_job.match_score} is unexpectedly low"
        # The top job should have matched skills
        assert len(top_job.matched_skills) > 0, "Top job has no matched skills"

        # Check DevOps job has lower score and lists missing skills
        devops_item = next((item for item in feed.items if "DevOps" in item.job.title or "Infrastructure" in item.job.title), None)
        if devops_item:
            print(f"\nDevOps Item Match Score: {devops_item.match_score}%")
            print(f"DevOps Missing Skills: {devops_item.missing_skills}")
            assert any(s in devops_item.missing_skills for s in ["Kubernetes", "Docker", "Terraform"]), "DevOps missing skills did not detect expected infrastructure tools"

        # Test Cold-Start Candidate: AI-strict recommender requires profile
        # signal (skills/headline/bio/resume text) and does not use heuristic
        # cold-start fallback.
        empty_profile = Profile(
            first_name="New",
            last_name="User",
            headline="",
            bio="",
            years_of_experience=None,
            skills=[],
        )
        try:
            ContentRecommender.recommend_jobs(profile=empty_profile, jobs=jobs, limit=5)
            assert False, "Expected RuntimeError for empty profile under AI-strict recommender"
        except RuntimeError as exc:
            assert "Insufficient profile data" in str(exc)

    print(">>> ContentRecommender service test PASSED!")


def test_recommendations_api():
    """Platform jobs appear only as strong matches: at least the job's reference
    candidate (every required skill verified at the required level). The same
    profile with experience only does not see the job; once its required skills
    are verified, it does, with the shortlist breakdown attached."""
    from uuid import UUID, uuid4

    from fastapi.testclient import TestClient

    from app.main import app
    from app.models.enums import JobStatus, ProficiencyLevel

    client = TestClient(app)
    with SessionLocal() as db:
        job = db.scalar(
            select(Job)
            .join(Job.skills)
            .where(Job.status == JobStatus.PUBLISHED, Job.source == "native", JobSkill.is_required.is_(True))
            .options(selectinload(Job.skills).selectinload(JobSkill.skill))
            .order_by(Job.created_at, Job.id)
            .limit(1)
        )
        assert job is not None, "seed corpus must contain a published platform job with required skills"
        job_id = str(job.id)
        required = [js.skill.name for js in job.skills if js.is_required]

    email = f"recs_{uuid4().hex[:8]}@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "Password123!", "role": "job_seeker"})
    assert r.status_code == 201, r.text
    body = r.json()
    h = {"Authorization": f"Bearer {body['access_token']}"}
    try:
        r = client.put("/api/v1/profiles/me", headers=h, json={
            "headline": job.title, "skills": [{"skill_name": n, "experience_months": 24} for n in required]})
        assert r.status_code == 200, r.text

        def feed():
            resp = client.get("/api/v1/recommendations", params={"limit": 50}, headers=h)
            assert resp.status_code == 200, resp.text
            return resp.json()

        before = feed()
        assert all(it["ranking"]["strong"] for it in before["items"] if it["source_group"] == "native")
        assert job_id not in {it["job"]["id"] for it in before["items"]}, "experience alone is below the bar"

        with SessionLocal() as db:
            prof = db.scalar(select(Profile).where(Profile.user_id == UUID(body["user"]["id"]))
                             .options(selectinload(Profile.skills).selectinload(ProfileSkill.skill)))
            for ps in prof.skills:
                if ps.skill.name in required:
                    ps.assessed_proficiency_level = ProficiencyLevel.EXPERT
            db.commit()

        after = feed()
        item = next((it for it in after["items"] if it["job"]["id"] == job_id), None)
        assert item is not None, "verified required skills meet the job's bar"
        assert item["source_group"] == "native" and item["match_tier"] == "strong"
        s = item["ranking"]
        assert s["strong"] is True and s["score"] >= s["reference_score"]
        assert {r["skill"] for r in s["verified_skills"]} == set(required)
        assert after["native_count"] >= 1 and "match_score" in item and "matched_skills" in item
    finally:
        with SessionLocal() as db:
            user = db.get(User, UUID(body["user"]["id"]))
            if user is not None:
                db.delete(user)
                db.commit()


if __name__ == "__main__":
    test_content_recommender_service()
    test_recommendations_api()

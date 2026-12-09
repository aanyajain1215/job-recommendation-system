# JobRec — AI/ML Job Recommendation System

JobRec is a full-stack job recommendation and career-path platform built with **Next.js (App Router)**, **FastAPI**, and **PostgreSQL + pgvector**. It combines retrieval, graph reasoning, neural ranking, calibration, contextual bandits, and LLM-assisted planning to deliver job matches, skill-gap insights, and roadmaps.

> **Note:** This README reflects the current implementation/workflow in this repository. For historical design intent, see [`docs/DESIGN.md`](docs/DESIGN.md).

## Current system at a glance

### Core capabilities
- **Job discovery & recommendations:** candidate generation + learned ranking + calibrated match scores
- **Live jobs:** query-time **Adzuna** results are fetched and merged into search/recommendation flows (transient `adzuna-*` listings, external apply). Native employer-posted jobs are supported in-app.
- **Career intelligence:** skill-gap analysis, roadmap generation, skill tests, resume optimization, and profile-driven personalization
- **Skill gaps everywhere:** every job in search, AI search and recommendations shows your gap (have / learning / transferable / missing), live listings included
- **Skills & experience from your resume:** skills, years and roles are extracted automatically and stay fully editable (claimed proficiency, years per skill, add/remove skills); each role has an employment type (full-time / part-time / internship / freelance, inferred from the title when unset) and the technologies used
- **Skill assessments (Copilot):** "Verify level" on a profile skill, or "verify my Python skill" in the chat, runs a 5-question multiple-choice test at the claimed level (basics, find-the-output, tricky concept, pick-the-right-code, find-the-output). The LLM only writes the questions (each is re-solved by the LLM to check its answer key, and options are shuffled in code); grading is deterministic: 3/5 verifies the tested level, fewer verifies one level lower, and 4/5+ offers a test one level higher. The answer key is never sent to the browser before the question is answered. Claimed and assessed proficiency are stored separately (`profile_skills.assessed_proficiency_level`).
- **Experience-aware matching:** overlapping roles are counted once; internships count separately at half weight; projects are counted but never turned into years; years never stand in for proficiency. Ranking uses the assessed level when one exists, otherwise the claimed one (feature values only; the M0–M5 models, calibration and bandit are unchanged, live Adzuna jobs included). Gap pages show proficiency and experience gaps, and roadmaps add "Strengthen <skill>: <weak topics>" steps from assessments.
- **Career goals (role/domain switchers):** profile form for target roles, interests and skills being learned; recommendations and the live feed follow these goals
- **Employer portal (`/hiring`):** company profile, post/edit/publish/close/duplicate postings, applicant pipeline per posting (applied → hired), talent matching, insights, what-if; dashboard with a hiring funnel across all postings, applicants awaiting review and recent hires
- **Admin console (`/admin`):** live usage (online now, active today/week/month), users, employers, applications, hires and hire rate, AI/ops metrics, scoring weights
- **Trust & safety:** job seekers can report a listing (scam, fee, misleading, …); one report per user, listings reported by 2+ users are prioritised in the admin "Reported by users" queue; admins remove (archived + locked — the employer cannot republish), dismiss or restore; heuristic suspicious-listing/employer scans
- **Auth/roles:** job seeker, employer, admin flows
- **Frontend UX (current):** yellow/blue high-visibility theme, no signup questionnaire (register → dashboard), no Tracker/Settings tabs, in-app job detail modal for live listings, local save support for external (Adzuna) jobs, currency-aware salary display (₹ for Indian listings, appropriate symbols by currency/location)

### ML/AI pipeline (M0–M5, current — trained on real data, Nov 2026)
| Stage | What runs in the app | Trained on (real data) | Held-out result vs baseline |
|---|---|---|---|
| **M0 Retrieval** | `BAAI/bge-base-en-v1.5` bi-encoder (off-the-shelf) → **cross-encoder** reranker fine-tuned by us | ~6k human-labelled resume–JD pairs ([Resume–JD Fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit)) | Test jobs never seen: AUC 0.556 → **0.631**, Spearman 0.095 → **0.219** vs the base cross-encoder |
| **M1 Skill graph** | **GraphSAGE** skill embeddings + curated prerequisite edges; isotonic-calibrated transfer evidence | **O*NET 31.0** (US Dept. of Labor, CC BY 4.0): 920 occupations, 2,622 technologies | Hidden 20% of occupation→tool links: AUC **0.964** (popularity 0.845, PPMI-SVD 0.958) |
| **M2 Ranking** | **DCN-v2** ranker over 31 serving-time features | **CareerBuilder (Kaggle 2012)**: 9,751 real applications to tech jobs by 6,427 users | Later-week users never seen: NDCG@10 **0.762** vs hand-written formula 0.605 (LightGBM 0.802); #1 job applied to: 58% vs 31% |
| **M3 Calibration** | Isotonic calibrator on DCN logits → **Top / Strong / Possible match** tiers in the UI | CareerBuilder validation week | Test ECE 0.046 → **0.019**; "Top" jobs applied to 52% vs "Possible" 10% |
| **M4 Bandit** | NeuralUCB exploration slot that **learns online from real interactions** (starts fresh) | — (offline policy only in a separate simulation study, `ml/artifacts/simulation/`) | Simulation only; not a real-data result |
| **M5 Planning** | 3-stage Agentic Planner–Critic roadmap pipeline with `agent_trace` | — | Evaluated on DB `(profile, job)` pairs (needs the database) |

**Career Copilot (chatbot, `/copilot`):** an LLM agent (Gemini/OpenAI/Ollama via native tool calling) that *uses* the pipeline above instead of replacing it. It picks tools — search, ranked matches (M0–M4, calibrated M3 tiers), per-job skill gaps, target-role gaps for switchers, saved jobs, resume tailoring, career-goal updates, long-term memory — and quotes their numbers verbatim; it never scores jobs itself. Chat reads the feed through `build_recommendation_feed` (read-only), so chat views are never logged as served impressions and never feed the bandit. With no LLM key it falls back to a deterministic intent router over the same tools. Code: `backend/app/services/agent/`, `backend/app/api/copilot.py`.

**Unified evaluation:** `backend/ml/evaluate_all.py` aggregates the reports above into `backend/ml/reports/master_project_evaluation.json` (M0–M4 run without a database). Details, method and limitations: `docs/PROJECT_STATE.md` §2a.

## Tech stack

- **Frontend:** Next.js 16 (App Router), React 19, Tailwind CSS 4, TanStack Query
- **Backend:** FastAPI, SQLAlchemy, Alembic, Pydantic v2
- **Database:** PostgreSQL + **pgvector**
- **ML:** PyTorch, sentence-transformers/cross-encoders, scikit-learn, LightGBM, NumPy, etc. (see `backend/requirements.txt`)
- **LLM layer:** provider-backed LLM features with validation/fallback behavior (configured via `.env`; optional depending on feature/flags)

## Repository layout

- `frontend/` — Next.js app (pages, components, API client, styling)
- `backend/` — FastAPI app, services, models, migrations, ML training/evaluation
  - `backend/app/api/` — API routers
  - `backend/app/services/` — recommendation, retrieval/rerank, roadmap, live jobs, etc.
  - `backend/ml/` — training/evaluation scripts, datasets, artifacts, reports
  - `backend/alembic/versions/` — DB migrations
- `docs/` — design and project state documentation
- `docker-compose.yml` — local stack (Postgres, backend, frontend)

## Prerequisites

- **Docker Desktop** with **Docker Compose v2** (recommended)
- Optional: **Adzuna API credentials** for live job fetch (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `ADZUNA_COUNTRY`)
- Optional: LLM provider credentials/flags for LLM-dependent features

## Run with Docker (recommended)

### 1) Configure environment
From the project root:

```powershell
Copy-Item .env.example .env
```

Update `.env` as needed:
- **Ports/URLs:** `FRONTEND_PORT`, `API_PORT`, `POSTGRES_PORT`, `NEXT_PUBLIC_API_URL`
- **Database:** `POSTGRES_*`, `DATABASE_URL`
- **Live jobs (Adzuna):** `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `ADZUNA_COUNTRY` (e.g. `in`)
- **LLM (optional):** provider/model/key flags as configured in your environment

### 2) Start the stack

```powershell
docker compose up --build
```

- Backend container runs migrations on startup (`alembic upgrade head`)
- Source volumes are mounted for local development; behavior may depend on container command/hot-reload setup

**After first build (normal restart):**

```powershell
docker compose up -d
```

### 3) Access the app
- **Frontend:** http://localhost:3000
- **Backend API:** http://localhost:8000
- **Swagger docs:** http://localhost:8000/docs
- **Health:** http://localhost:8000/api/v1/health
- **Readiness:** http://localhost:8000/api/v1/health/ready
- **Postgres (host):** `localhost:55432` (container listens on `5432` internally)

### 4) Demo data and credentials
On a fresh database, seed the demo accounts and the golden job corpus (idempotent; CI runs this too):

```powershell
docker compose exec backend python -m scripts.seed_demo
```

- **Job seeker:** `aanya.seeker@example.com` / `Password123!`
- **Employer:** `recruiter@technova.io` / `Password123!` (owns the seeded TechNova postings)
- **Admin:** `admin.qa@jobrec.io` / `Password123!` (admin console: usage stats, reported listings, moderation)

## Common Docker commands

```powershell
# Start detached
docker compose up -d

# Rebuild images (after dependency/Dockerfile changes)
docker compose up --build -d

# Status / logs
docker compose ps
docker compose logs -f backend
docker compose logs -f frontend

# Restart a service
docker compose restart frontend

# Stop / remove containers
docker compose stop
docker compose down
```

> Use `docker compose up --build` when dependencies or Docker build inputs change. For routine restarts, `docker compose up -d` (or `docker compose start` for stopped containers) is sufficient.

## Workflow notes

- **Live Adzuna jobs:** fetched at query time and processed through search/recommendation pipelines. Listings are transient (`adzuna-*`), open externally for apply, and are not stored as native DB job rows.
- **Saving jobs:** native jobs use backend persistence; live external Adzuna listings are saved locally in the browser (Saved Jobs view) because they are not DB records.
- **Currency display:** salary formatting is location/currency-aware (e.g. Indian listings show **₹/L/Cr** where applicable).
- **Frontend caching:** after UI/theme changes, do a hard refresh (`Ctrl+Shift+R`) or use incognito if you see stale styling/routes.

## Local development (without Docker)

Requires **Python 3.13+**, **Node.js 22+**, and **PostgreSQL (pgvector-enabled)**.

1. Create/configure `.env` and ensure `DATABASE_URL` points to your local Postgres.
2. **Backend** (`backend/`):
   ```powershell
   pip install -r requirements.txt
   alembic upgrade head
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
3. **Frontend** (`frontend/`):
   ```powershell
   npm ci
   npm run dev
   ```
4. Ensure frontend API env vars point to the backend (e.g. `NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1`).

## Evaluation & model workflows

Run from `backend/` (with required environment, DB access, and dependencies configured):

```powershell
# Unified M0–M5 evaluation (writes master report)
python ml/evaluate_all.py

# Bandit/OPE evaluation (as used by project scripts)
python ml/eval_bandit.py
```

- **Master report:** `backend/ml/reports/master_project_evaluation.json`
- **Model artifacts:** `backend/ml/artifacts/`
- **Datasets/reports:** `backend/ml/datasets/`, `backend/ml/reports/`

> Some fine-tuned model weight files (e.g. large `.safetensors`) may be kept local/untracked due to size. Regeneration/training scripts (e.g. bi-encoder/cross-encoder trainers) are available in `backend/ml/` when the full training environment is set up.

## Testing

```powershell
# Backend: migrate + seed a test database first (same as CI)
cd backend
alembic upgrade head
python -m scripts.seed_demo
python -m pytest tests -q

# Frontend
cd frontend
npx tsc --noEmit
npm run build
```

> Test/runtime behavior may depend on external services, DB state, model artifacts, and strict/LLM configuration flags.

## Database migrations

- Alembic versions: `backend/alembic/versions/`
- Current migration chain runs linearly through **`0021_ranking_overhaul`** (`0015_career_goals` → `0016_copilot` → `0017_admin_trust` → `0018_job_reports` → `0019_skill_assessments` → `0020_mcq_assessments` → `0021_ranking_overhaul` on top of `0014_phase2_traceability`)
- Docker startup applies migrations automatically; for local runs use `alembic upgrade head`

## Additional docs

- [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) — **start here**: how the app works for job seekers, recruiters and admins, native vs Adzuna jobs, and every ML model with how they feed each other
- [`docs/DESIGN.md`](docs/DESIGN.md) — original/expanded technical design (historical reference)
- [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md) — project state snapshot and operational notes
- [`docs/RANKING_OVERHAUL.md`](docs/RANKING_OVERHAUL.md) — Dec 2026 ranking overhaul: separate native / Adzuna ranking, models and results, migration 0021, cut-over and rollback
- ML reports under `backend/ml/reports/` — latest evaluation outputs (when generated)

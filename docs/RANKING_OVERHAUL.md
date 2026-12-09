# Ranking overhaul (Dec 2026)

Snapshot: **2026-12-09**, branch `feature/ranking-overhaul`, migration `0021_ranking_overhaul`.

Platform (native) jobs and Adzuna jobs are now ranked by two separate,
data-trained pipelines. No ranking weight is typed in by hand: each one is
learned, chosen on validation data and reported on a held-out test set.

## 1. What changed in the product

| Area | Change |
|---|---|
| Find Jobs | Search-first (no list until a search or filter). Criteria live in the URL. Salaries in the job country's currency. Adzuna is queried in the country of the location (one search per preferred-location country, max 3, in parallel). Provider errors are reported, not shown as an empty list; only transient errors (5xx) are retried; long queries retry with their first three words; the page gives up after 25 s with a message. |
| Profile | Resume fills graduation year and highest education (marked `resume`; a user edit is never overwritten). Career goals: preferred locations, salary range + currency, job types, work modes. Skill experience in years + months; the level is derived from it (learned bands: beginner 0-14 months, intermediate 15-29, advanced 30+). Blank = "Experience not set". Verified level and score shown separately, with Verify / Reverify on every skill. |
| Skill test | 8 multiple-choice questions at one level, pass mark 5. Starts at the verified level, else the experience level. Failing a harder test never lowers the verified level; failing at or below it keeps it once (warning), a second failure in a row sets it to what the answers support. The latest result counts; every attempt is kept. |
| AI Recommendations | Strong matches only, in two sections (platform first, then Adzuna), each with a "Why this match" breakdown. |
| Employers | Required level per skill replaces the importance-weight slider. Applicants ranked by shortlist chance (the same number the candidate sees), skills split into verified / not yet verified / missing. Posting What-If works on required levels. |
| Admin | "Adzuna job ranking" panel: a 0-3 multiplier per agreed criterion on its learned effect (1.0 = as learned), preference model on/off, strong cut-off override, reset to learned. The old 8-weight editor is labelled legacy (skill-gap fallback only). |
| Removed | Seeker What-If simulator (page, nav link, `/simulate` and `/simulations` API). Stored simulation rows are kept. The roadmap's simulator service and the employer posting What-If remain. |
| M4 | Feedback-based weight learning is off (`PERSONALIZATION_ENABLED=false`, overrides the `BANDIT_*` flags). Feedback is still saved. |

## 2. How ranking works

### Platform jobs: P(recruiter shortlists the candidate)

1. Each job skill is matched against the candidate's evidence relative to its
   required level: verified above / at / below, experience only at / below,
   experience not set, or missing. A blank required level is taken from the
   job-level classifier's seniority prediction.
2. The recruiter conjoint model (mixed logit) turns that evidence and the
   candidate's career stage into P(shortlist) (`app/services/ranking/native.py`).
3. **Strong match:** P(shortlist) is at least that of the job's *reference
   candidate*: every required skill verified at exactly the required level
   with an ordinary pass, none of the nice-to-have skills, and the user's own
   career stage. The bar is computed per job by the same model; a job that
   lists no skills is never strong. Career stage changes the order, not
   whether a job shows.
4. The feed, the skill-gap page and the employer's applicant list call the same
   function, so candidate and employer see the same score.

### Adzuna jobs: P(fit) x P(apply)

1. Criteria features (`app/services/criteria_features.py`): skill coverage,
   resume-job text fit (fine-tuned cross-encoder), education, experience vs
   years asked, graduation year, career stage vs job level (job-level classifier).
2. **P(fit):** LightGBM LambdaRank, monotone in skill coverage and text fit,
   Platt-calibrated on validation (`ml/artifacts/criteria_ranker_v2*`).
   Explanations are TreeSHAP contributions grouped by criterion; admin
   multipliers scale them, so 1.0 reproduces the model exactly.
3. **P(apply):** seeker conjoint model (mixed logit, Halton draws) on location,
   salary vs expectation, work mode and job type.
4. **Strong match:** P(fit) >= 0.499 (max F0.5 for "Good fit" on validation)
   and P(apply) >= 0.5. Skill-test results are not used for Adzuna jobs.

### Supporting models

| Model | File(s) | Purpose |
|---|---|---|
| Job-level classifier | `job_level_classifier_v1/` (BGE fine-tune), `job_level_tfidf_v1.joblib` | Seniority of a posting (6 LinkedIn levels); BGE 0.55 + TF-IDF 0.45 ensemble |
| Experience prior | `experience_prior_v1.json` | P(level given months of experience); the profile bands |
| IRT | `irt_params_v1.json` (not yet written) | Scores skill-test answers; needs >= 200 real answers, until then the 5-of-8 pass mark |
| Conjoint | `conjoint_preferences_v1.json` | Recruiter (shortlist) and seeker (apply) models; **fitted on SYNTHETIC responses** |

The server loads these in a background thread at start-up
(`app/services/ranking/warmup.py`, `RANKING_WARMUP=true`): the job-level model
takes about a minute on CPU.

## 3. Results

Adzuna fit model, chosen on validation NDCG@10 among all full models
(`ml/reports/criteria_ranker_selection.json`, local: reports are git-ignored); test used once:

| Model | Val NDCG@10 | Test NDCG@10 | Test AUC (any fit) |
|---|---|---|---|
| **LightGBM LambdaRank, monotone (served)** | **0.829** | **0.776** | **0.673** |
| XGBoost rank:ndcg | 0.826 | 0.755 | 0.663 |
| MLP | 0.794 | 0.718 | 0.622 |
| EG-NAM (interpretable, kept as `criteria_ranker_v1`) | 0.777 | 0.735 | 0.609 |
| Logistic regression | 0.775 | 0.709 | 0.626 |
| Cross-encoder text fit only | 0.784 | 0.694 | 0.631 |

- LightGBM vs EG-NAM on test: +0.041 NDCG@10, paired job-level bootstrap 95% CI [0.003, 0.077], p = 0.018.
- Data: Resume-JD Fit (human labels), split by job: 5,398 / 843 / 1,759 pairs (238 / 42 / 71 jobs).
- Calibration: Platt a = 0.665, b = -0.367; test ECE 0.07.
- Strong cut-off: flags 32% of test pairs; 65% of them are fits (base rate 51%); "Good fit" precision 0.33 (base 0.26).
- Share of explanation: text fit 35%, experience 24%, skills 15%, career stage 10%, education 8%, graduation year 8%.
- Cross-encoder text fit is cross-fitted (5 job-grouped folds) for training rows: AUC train 0.69 / val 0.74 / test 0.63, so the ranker does not learn to over-trust it.

Job-level classifier, test macro-F1 (full text / first 500 characters): rules 0.327 / 0.305, TF-IDF 0.657 / 0.644, BGE 0.708 / 0.700, **ensemble 0.709 / 0.701** (best BGE epoch 2 of 3 on validation).

## 4. Reproduce

Training environment: `backend/.venv`, `pip install -r backend/ml/requirements-train.txt` (CUDA build of torch). Run from `backend/`; scripts refuse to overwrite existing artifacts.

```
python -m ml.train_experience_prior
python -m ml.conjoint_design            # questionnaire design
python -m ml.conjoint_synthetic         # SYNTHETIC responses (replace with the real survey)
python -m ml.conjoint_fit
python -m ml.train_job_level            # BGE fine-tune (GPU, ~2.5 h on an RTX 4050) + TF-IDF
python -m ml.ce_crossfit                # out-of-fold text-fit scores (GPU)
python -m ml.train_criteria_ranker features
python -m ml.train_criteria_ranker train 40
python -m ml.train_criteria_ranker select
python -m ml.train_irt --db-url <db>    # writes nothing below 200 answers
```

`model.safetensors` weights are git-ignored (size). Copy them from a machine
that has them and check the copy with `sha256sum -c` against
`backend/ml/artifacts/CHECKSUMS_ranking_overhaul.sha256` (skip the `#` line),
or retrain with `python -m ml.train_job_level` (a retrain gives similar but
not byte-identical weights).

## 5. Database: migration 0021

Additive only; nothing is dropped and old columns keep being written.

- `profiles`: `graduation_year` (+ `_source`), `education_level` (+ `_source`), `preferred_employment_types`, `preferred_work_modes` (backfilled from `preferred_work_mode`).
- `profile_skills`: `experience_months` (backfilled from years x 12), `verified_score`, `verified_assessment_id` (backfilled from the latest completed test), `failed_attempts_at_level`.
- `skill_assessments`: `proficiency_score`, `correct_count`, `question_count` (backfilled from items), `pass_mark`, `passed`, `theta`, `p_at_or_above`, `scoring_method`.
- `job_skills`: `required_proficiency`.

**Drill (2026-12-09):** the live database (`jobrec-aanya-postgres`, 37 tables, 1,439 rows) was dumped read-only and restored into a throwaway container on port 55434 with a new volume. Upgrade, downgrade and re-upgrade each kept every pre-existing column identical (per-table checksums against the live database); the downgrade removed all new columns; the live database stayed at 0020 and unchanged. Full test suite on the copy at 0021: 422 passed; 4 failures (skill-gap / roadmap API) also fail on `verify-skill` with the same data.

## 6. Cut-over and rollback

The backend container runs `alembic upgrade head` on every start, so starting
it on this code migrates the database. The live stack is compose project
`jobrec-aanya` (`docker-compose.yml` + `docker-compose.aanya.yml`, `.env`).
Running the same project name from the feature worktree reuses the same
volumes (same database) and mounts the new code; the main checkout and
`verify-skill` are not touched.

**Cut-over** (from the feature worktree, with `.env` and `docker-compose.aanya.yml` copied from the main checkout):

1. Back up: `docker exec jobrec-aanya-postgres pg_dump -U jobrec -d jobrec -Fc -f /tmp/pre_0021.dump`, then `docker cp` it out and keep it.
2. Record checksums of every table (read-only).
3. `docker compose -p jobrec-aanya -f docker-compose.yml -f docker-compose.aanya.yml up -d --no-deps backend frontend` (migrates to 0021 on start; `--no-deps` leaves the postgres container alone). Add `--build` only if dependencies changed (they did not). `frontend/node_modules` in the worktree must be a plain folder, not a link to another checkout: Next.js refuses links that leave the mounted folder.
4. Check: `alembic_version` = `0021_ranking_overhaul`, checksums of all pre-existing columns unchanged, `/api/v1/health` = 200, pages load.

**Rollback:**

1. From the feature worktree: `docker compose -p jobrec-aanya -f docker-compose.yml -f docker-compose.aanya.yml stop backend`.
2. Still from the feature worktree (the 0021 file must exist): `docker compose -p jobrec-aanya -f docker-compose.yml -f docker-compose.aanya.yml run --rm backend alembic downgrade 0020_mcq_assessments`.
3. From the main checkout (`verify-skill`): `docker compose -p jobrec-aanya -f docker-compose.yml -f docker-compose.aanya.yml up -d --no-deps --force-recreate backend frontend`.
4. Check: `alembic_version` = `0020_mcq_assessments`, checksums equal the pre-cut-over record.
5. Last resort: restore the step-1 dump into the database.

**Done 2026-12-09:** backup `db_backups/jobrec-aanya_pre_0021_20261209.dump` and checksum record `db_backups/checksums_pre_0021_20261209.json` (next to the repositories, not in git). After the cut-over the live database is at 0021, all 37 tables keep every pre-existing column identical (20 users, 15 profiles, 7 jobs, 4 applications, 10 skill tests), 63 skills got experience months and 3 got their verifying test linked.

## 7. Known limitations

- Both conjoint models are fitted on synthetic survey responses (labelled SYNTHETIC in the app) until the real questionnaire (`ml/data/conjoint/questionnaire.md`) is run; refit with `ml.conjoint_fit`.
- The synthetic recruiter model penalises a missing nice-to-have skill and a fresher applying to a mid-level role heavily; the per-job reference bar keeps this from emptying the feed, but the weights themselves should be checked against the real survey.
- Text fit generalises only moderately (test AUC 0.63) and "Good fit" is hard to separate (precision 0.33 vs base 0.26).
- IRT scoring is inactive until 200 real answers exist (13 today).
- The job-level model needs about a minute to load on CPU (background warm-up).

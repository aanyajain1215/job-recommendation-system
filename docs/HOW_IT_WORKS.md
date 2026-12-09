# JobRec: how the project works (verify-skill V2)

This guide explains the whole system as it stands on branch `verfiy-skill-V2`:
what the app does for job seekers, recruiters and admins, how jobs posted on
the platform ("native") and jobs pulled live from Adzuna ("non-native") are
handled, and, in most detail, how the machine-learning models work and how the
output of one model becomes the input of another.

For the change log of this release see section 9. For exact commands, results
tables and the rollback procedure see [`RANKING_OVERHAUL.md`](RANKING_OVERHAUL.md).

---

## 1. The big picture

JobRec matches job seekers with jobs. There are two kinds of jobs, and they are
treated differently because we know very different things about them.

| | Native jobs | Adzuna (non-native) jobs |
|---|---|---|
| Where they come from | Posted by recruiters on JobRec | Fetched live from the Adzuna job API at search time |
| Stored in our database | Yes | No (only shown; a user can save one in the browser) |
| What we know about the job | Structured skills, which are required, the **required level** per skill, role level, salary, location | Title, a text snippet of the description, location, salary (sometimes estimated by Adzuna), job type |
| Who sees the applicants | The recruiter, inside JobRec | Nobody inside JobRec: "Apply" opens the employer's site |
| Question the ranking answers | "Would this recruiter shortlist this candidate?" | "Does this candidate fit this job, and would they want it?" |
| Ranking model | Recruiter conjoint model: P(shortlist) | LightGBM fit model: P(fit), times the seeker conjoint model: P(apply) |
| Do skill tests count? | Yes, verified levels are central | No (the posting has no required levels to compare with) |

Both rankings are learned from data; no ranking weight is typed in by hand.

### Tech stack

- **Frontend:** Next.js 16 (App Router), React 19, Tailwind CSS 4, TanStack Query.
- **Backend:** FastAPI, SQLAlchemy 2, Alembic migrations, Pydantic v2.
- **Database:** PostgreSQL with pgvector (vector search on embeddings).
- **ML:** PyTorch, sentence-transformers / Hugging Face transformers, LightGBM, scikit-learn.
- **LLM:** writes the skill-test questions and powers the Career Copilot chat (OpenAI by default; Gemini optional for resume parsing).

---

## 2. Job seekers

### 2.1 Profile

The profile is the input to every model, so most of the profile work in this
release is about collecting the right facts.

- **Resume upload.** The resume is parsed into text, skills, work history and
  education. Graduation year and highest education are filled in from it and
  marked "from resume". If the user edits a value, the user's value wins and a
  later resume upload never overwrites it.
- **Career goals.** Preferred locations (several), expected salary range and
  currency, job types (full-time, internship, ...) and work modes (remote,
  hybrid, on-site). These feed the seeker preference model (section 5.5).
- **Skills with experience.** For each skill the user enters years and months
  of experience. The level shown ("From experience: Intermediate") is not typed
  by the user: it comes from the **experience prior** model (section 5.4).
  Its bands are 0 to 14 months Beginner, 15 to 29 Intermediate, 30 or more
  Advanced. A blank means "Experience not set", never a silent Beginner.
- **Verified level and score.** Shown separately from the experience level,
  with a Verify or Reverify button on every skill (section 2.2).

### 2.2 Skill verification test

1. The user starts a test for a skill. It starts at their verified level, or
   else the level their experience implies; they can choose a higher one, up to
   Expert.
2. The test has **8 multiple-choice questions at that one level**, two of each
   type: basics, find-the-output, tricky concept, pick-the-right-code.
3. The LLM only writes the questions. Each question is checked against a schema
   and then solved again by the LLM without the answer key; if the two
   disagree, the question is regenerated. Options are shuffled in code. The key
   stays on the server until the question is answered, and answers are compared
   with the key in code (the LLM never grades).
4. **Pass mark: 5 of 8.** (Once 200 real answers exist, the IRT model in
   section 5.6 takes over scoring.)
5. Result rules:
   - pass above the current verified level: upgraded to the tested level;
   - fail above the current level: the earlier verified level stays;
   - fail at or below the current level: the first time the level stays and the
     user is warned; a second failure in a row moves it to what the answers
     support;
   - the latest result counts, and every attempt stays in the history.

### 2.3 Find Jobs (search)

- **Search-first:** nothing is listed until the user types a search or picks a
  filter. The search and filters live in the URL, so a search can be shared.
- **One page, two sources.** Platform matches come first (database search with
  full-text ranking), then live Adzuna results fill the page. Every filter is
  applied to both.
- **Right country, right currency.** A location such as "London" is sent to
  Adzuna's UK index and salaries show in GBP; Indian locations show INR.
- **Honest errors.** If Adzuna fails, the page says so instead of showing an
  empty list. Only temporary errors (like 503) are retried, long queries are
  retried with their first three words, and the page stops waiting after 25 s
  with a message.

### 2.4 AI Recommendations

Shows **strong matches only**, in two sections:

1. **Posted on this platform.** A native job appears when the user's shortlist
   chance is at least the job's bar (section 4.1). Card text, for example: "62%
   chance a recruiter shortlists you ... The bar for a strong match here is
   41%."
2. **Live from Adzuna.** An Adzuna job appears when its fit probability is at
   least 0.499 and the user's apply probability is at least 0.5 (section 4.2).

Each card has a "Why this match" breakdown: per skill for native jobs, per
criterion (skills, resume text, experience, education, graduation year, career
stage) and per preference for Adzuna jobs.

### 2.5 Skill gap, roadmap, saved jobs, applying

- **Skill gap page** (native or stored jobs): the same score as the feed, the
  skills split into verified, not yet verified and missing, and the bar for a
  strong match.
- **Roadmap:** an agentic planner builds a learning plan for the missing skills
  of a chosen job (unchanged in this release).
- **Applying:** native jobs are applied to inside JobRec, so the recruiter sees
  the application. Adzuna jobs open the employer's site.
- **Removed:** the job seeker's What-If simulator (page, menu link, API). Old
  simulation records remain in the database.

---

## 3. Recruiters (employers) and admins

Recruiters only deal with native jobs; Adzuna jobs have no recruiter inside
JobRec.

### 3.1 Posting a job

The posting form asks, per skill, whether it is required or nice to have, and
the **required level** (Beginner to Expert, or "From role level"). This
replaces the old importance-weight slider. "From role level" means the job-level
classifier (section 5.3) reads the posting and decides the level.

### 3.2 Applicants

For each posting, applicants are ranked by **P(shortlist)** from the recruiter
conjoint model: exactly the same function and number the candidate sees for that
job. Each applicant's skills are split into verified (and at what level against
the requirement), not yet verified (experience only), and missing. Only people
who applied are ever shown, and nothing is auto-rejected: the score assists the
recruiter, the recruiter decides.

### 3.3 Posting What-If

A recruiter can change the required level of a skill, or drop a requirement, and
see before/after: how many profiles on the platform hold all required skills
(a count only), the average shortlist chance of their own applicants, and a
posting-quality score. The posting is not changed until they apply the change.

### 3.4 Admins

- **Adzuna job ranking panel:** one multiplier from 0 to 3 per criterion on the
  criterion's learned effect (1.0 = exactly as learned, 0 = ignore it). Admins
  can also switch the preference model off and override the strong-match
  cut-off; "Reset to learned" restores everything. The panel shows the model's
  test results and how much each criterion matters.
- **Legacy component weights:** the old 8-weight editor; it now only affects the
  skill-gap page's fallback score.
- Moderation (reported jobs, suspicious employers), skill merging and job
  management are unchanged.
- **M4 (learning ranking weights from feedback) is off**
  (`PERSONALIZATION_ENABLED=false`). Feedback is still saved.

---

## 4. How a job gets its score

### 4.1 Native jobs: P(recruiter shortlists this candidate)

```
candidate profile ──► for each job skill: evidence category ──┐
                       (verified above/at/below the level,    │
                        experience at/below, not set, missing) │
job posting ─────────► required level per skill ──────────────┤──► recruiter conjoint model ──► P(shortlist)
   (blank level ──► job-level classifier ──► implied level)    │
candidate career stage (graduation year, work years) ──────────┘
```

**Step 1. Find candidates.** The feed first retrieves native jobs that could be
relevant: pgvector nearest neighbours between the profile embedding and job
embeddings (BGE bi-encoder), plus full-text search, plus skill overlap, merged
with reciprocal rank fusion. This only decides which jobs get scored.

**Step 2. Required level of each skill.** The recruiter's level, or, if left
blank, the level implied by the job-level classifier's prediction for the
posting (its probability over six seniority classes is mapped to the four skill
levels and the median is taken).

**Step 3. Evidence for each skill.** The candidate's skill falls into one of the
categories recruiters judged in the survey:

| Category | Meaning |
|---|---|
| verified above / at / below | Passed a skill test, at a level above / equal to / below the required one |
| experience at / below | Not tested; experience suggests the level is / is not reached |
| not set | Skill listed, no experience entered, not tested |
| missing | Not on the profile |

Categories are probabilities, not hard labels. For "experience only", the
experience prior gives P(level reached | months), so 20 months against an
Intermediate requirement is partly "at" and partly "below".

**Step 4. Combine.** Required skills form the "main skill" attribute (averaged
over the required skills); nice-to-have skills form the "secondary skill"
attribute; a verified skill also brings the test result (High = 7 or 8 of 8,
otherwise Moderate); the candidate's career stage interacts with the role type
(internship, entry, mid). The recruiter conjoint model turns this into a
probability that the recruiter shortlists the candidate rather than passing.

**Step 5. Strong match.** The model also scores a **reference candidate** for
the same job: every required skill verified at exactly the required level, an
ordinary (Moderate) test result, none of the nice-to-have skills, and the
user's own career stage. The job is a strong match when the user's P(shortlist)
is at least the reference's. So:

- experience alone never reaches the bar, verifying the required skills does;
- nice-to-have skills and High test results move a job up once it is in;
- career stage changes the order, not whether a job shows;
- a job with no skills listed is never "strong" (nothing to compare with).

Example (real full-stack job, 4 required skills): nothing verified 13% (bar
41%, not shown); 3 of 4 verified 34% (not shown); all 4 verified at the required
level 41% (shown); all 4 verified with 8 of 8 on the tests 56% (shown, ranked
higher).

Why a per-job bar and not a fixed 50%: the recruiter model is fitted on
synthetic survey data and it heavily penalises a missing nice-to-have and a
fresher applying to a mid-level role, so a candidate with every required skill
verified could still score 41%. A fixed 50% would have left the platform
section almost always empty.

### 4.2 Adzuna jobs: P(fit) × P(apply)

```
resume text + job text ──► cross-encoder ──► text fit (0..1) ──────────┐
job title + text ──► job-level classifier ──► P(6 seniority levels) ────┤
profile + job text ──► criteria features (skills, degree, years,       ├──► LightGBM fit model ──► P(fit)
                       graduation, fresher wording) ────────────────────┘                          │
                                                                                                    ├─► match = P(fit) × P(apply)
profile goals + job location/salary/mode/type ──► seeker conjoint model ──► P(apply) ───────────────┘
```

**Step 1. Fetch.** The feed builds a query from the profile (target role,
headline, skills) and searches Adzuna once per country among the preferred
locations (at most 3 countries, in parallel). Duplicates and out-of-domain
postings are dropped.

**Step 2. Features for each (candidate, posting) pair.** The same code
(`app/services/criteria_features.py`) computes them in training and in the app:

| Criterion | Features |
|---|---|
| Skills | share of the job's skills the candidate has (required count 1, "nice to have" 0.5), whether the job lists skills, how many |
| Resume text fit | cross-encoder probability that resume and job match |
| Education | candidate's highest degree, degree the job asks for, the gap, whether "or equivalent experience" is accepted |
| Experience | candidate's professional years, years the job asks for, the gap (each with a "known" flag) |
| Graduation year | years since (or until) graduation |
| Career stage | whether the job asks for freshers, expected seniority level and P(internship or entry) from the job-level classifier |

**Step 3. P(fit).** The LightGBM ranker (section 5.2) scores the pair; the score
is turned into a calibrated probability.

**Step 4. P(apply).** The seeker conjoint model (section 5.5) scores the job's
location (preferred city, same state, elsewhere; remote counts as preferred),
work mode, salary relative to the user's expectation (converted to a common
currency) and job type.

**Step 5. Strong match and order.** Strong when P(fit) ≥ 0.499 and
P(apply) ≥ 0.5; the card's match % is 100 × P(fit) × P(apply). A preference the user did not
give is treated as unknown, not as a mismatch, and an admin can switch the
preference side off.

### 4.3 Where each score appears

| Page | Native job | Adzuna job |
|---|---|---|
| AI Recommendations | P(shortlist) and bar | P(fit), P(apply), match |
| Skill gap | P(shortlist) and bar | Fit breakdown (stored Adzuna jobs) |
| Recruiter's applicant list | Same P(shortlist) | — |
| Posting What-If | Average P(shortlist) before / after | — |
| Find Jobs | Search relevance only | Search relevance only |

---

## 5. The machine-learning models

Seven models are involved. Each was compared with simpler baselines, chosen on
validation data, and reported once on a held-out test set.

### 5.1 Model map: who feeds whom

```mermaid
flowchart LR
  subgraph Profile
    R[Resume text]
    M[Skill months]
    T[Test answers]
    G[Goals: location, salary, mode, type]
    E[Graduation year, degree, work years]
  end
  subgraph Job
    J[Title + description]
    L[Required levels]
    P[Location, salary, mode, type]
  end
  EP[Experience prior] -->|"level probabilities"| EV[Skill evidence]
  M --> EP
  T --> IRT[IRT scoring] -->|"verified level and score"| EV
  EP -->|prior| IRT
  J --> JL[Job-level classifier]
  JL -->|"implied level when blank"| L
  L --> EV
  EV --> RC[Recruiter conjoint] -->|"shortlist chance and bar"| NATIVE[Native ranking]
  E --> RC
  R --> CE[Cross-encoder] -->|"text fit"| CF[Criteria features]
  J --> CE
  J --> CF
  E --> CF
  JL -->|"seniority probabilities"| CF
  CF --> LGB[LightGBM fit model] -->|"fit probability"| EXT[Adzuna ranking]
  G --> SC[Seeker conjoint]
  P --> SC -->|"apply probability"| EXT
  R --> BI[BGE bi-encoder] -->|"embeddings"| RET[Native retrieval] --> NATIVE
```

In words:

- The **job-level classifier** is shared: it fills in blank required levels for
  native jobs, and gives two of the Adzuna fit model's features.
- The **experience prior** is shared: it sets the profile's experience level,
  gives P(level reached) for experience-only skills in native ranking, and is
  the prior that IRT combines with test answers.
- **IRT** (once active) turns test answers into a verified level and a 0 to 100
  score; the verified level drives native ranking.
- The **cross-encoder** gives the text-fit feature, the strongest input of the
  Adzuna fit model.
- The **two conjoint models** are the final step of each pipeline: recruiter
  for native jobs, seeker for Adzuna jobs.

### 5.2 Adzuna fit model (LightGBM LambdaRank)

- **Question:** how well does this candidate fit this job?
- **Data:** Resume-JD Fit (Hugging Face), resume and job-description pairs
  labelled by people as No fit / Potential fit / Good fit. Split by job, so test
  jobs are never seen in training: 5,398 training, 843 validation and 1,759 test
  pairs (238 / 42 / 71 jobs).
- **Inputs:** the 18 criteria features of section 4.2.
- **Model:** gradient-boosted trees trained to rank candidates per job
  (LambdaRank, NDCG objective), with **monotone constraints**: more matching
  skills or better text fit can never lower the score.
- **Selection:** compared with XGBoost ranking, an MLP, an interpretable additive
  model (EG-NAM), logistic regression and text fit alone; picked by validation
  NDCG@10. The test set was used once.

| Model | Validation NDCG@10 | Test NDCG@10 | Test AUC (any fit) |
|---|---|---|---|
| **LightGBM LambdaRank, monotone (served)** | **0.829** | **0.776** | **0.673** |
| XGBoost rank:ndcg | 0.826 | 0.755 | 0.663 |
| MLP | 0.794 | 0.718 | 0.622 |
| EG-NAM (kept for comparison) | 0.777 | 0.735 | 0.609 |
| Logistic regression | 0.775 | 0.709 | 0.626 |
| Cross-encoder text fit only | 0.784 | 0.694 | 0.631 |

  NDCG@10 measures how well the top 10 candidates for a job are ordered (1 is
  perfect). LightGBM beats EG-NAM on test by 0.041 (95% bootstrap interval
  0.003 to 0.077 over jobs, p = 0.018).
- **Calibration:** the raw score s becomes P(fit) = sigmoid(0.665·s − 0.367)
  (Platt scaling fitted on validation); test calibration error 0.07.
- **Cut-off 0.499:** chosen on validation to maximise F0.5 for "Good fit"
  (precision weighted above recall, so the feed is not flooded). On test it
  flags 32% of pairs, and 65% of those are real fits (base rate 51%).
- **Explanations:** TreeSHAP splits each score into one contribution per
  feature; contributions are summed per criterion for the card. Share of the
  explanation: resume text fit 35%, experience 24%, skills 15%, career stage
  10%, education 8%, graduation year 8%. Admin multipliers scale these
  contributions, so 1.0 everywhere reproduces the model exactly.

### 5.3 Job-level classifier (posting → seniority)

- **Question:** what seniority is this posting for: Internship, Entry level,
  Associate, Mid-Senior level, Director or Executive?
- **Data:** LinkedIn job postings 2023 to 2024 (OpenML 45952), the level chosen
  by the poster as the label. Duplicates collapsed, split **by company** (a
  company's postings never straddle train and test): 65,820 / 8,506 / 8,728.
- **Models:** the old regex rules (baseline), TF-IDF + logistic regression,
  BGE-base fine-tuned for classification (30% of training texts cut to snippet
  length because Adzuna only returns a snippet), and a weighted average of the
  last two.
- **Result (test macro-F1, full text / first 500 characters):** rules 0.327 /
  0.305, TF-IDF 0.657 / 0.644, BGE 0.708 / 0.700, **ensemble 0.709 / 0.701**
  (served, weight 0.55 BGE + 0.45 TF-IDF, tuned on validation).
- **Used by:** native ranking (implied required level when the recruiter left
  it blank: Internship and Entry → Beginner, Associate → Intermediate,
  Mid-Senior → Advanced, Director and Executive → Expert) and the Adzuna fit
  model (expected seniority and P(junior)).

### 5.4 Experience prior (months of experience → skill level)

- **Question:** given N months with a skill, how likely is each level?
- **Data:** about 39,000 LinkedIn postings that state both the years they
  require and the seniority level: the market's own mapping from years to
  level (same level mapping as above). Company-disjoint split.
- **Models:** cumulative (ordinal) logit on log-years, on a spline, on a
  monotone spline, and an unordered multinomial logit; a rule that more
  experience must never lower P(level ≥ L) was set before fitting. Chosen: the
  **monotone-spline ordinal logit** (lowest validation log loss among models
  that obey the rule). Test log loss 1.01 against 1.11 for "ignore experience".
- **Outputs:** the full P(level | months) table, and the display bands (median
  level): 0 to 14 months Beginner, 15 to 29 Intermediate, 30+ Advanced.
- **Used by:** the profile page, native ranking (experience-only skills) and IRT
  (as the prior).

### 5.5 Conjoint models (recruiter and seeker preferences)

**What conjoint analysis is.** Respondents see pairs of options described by
attributes (for a seeker: two job offers differing in salary, location, work
mode and type) and pick A, B or "neither". A choice model then estimates how
much each attribute level is worth (its part-worth). The questionnaire and
design are in `backend/ml/data/conjoint/`.

**Important: both models are currently fitted on SYNTHETIC responses**,
generated to look like plausible human answers (with noise, inconsistent and
lazy respondents, duplicates), and the app labels these scores as synthetic.
When the real survey is run, its CSV export replaces the synthetic file and
`python -m ml.conjoint_fit` refits both models; nothing else changes.

**Fitting pipeline:** de-duplication (double submissions, edited
re-submissions), quality screening (failed attention check, straight-lining,
"neither" to almost everything), then three model families by maximum
likelihood: conditional logit (MNL), panel mixed logit (MXL, random
coefficients, Halton draws), and latent-class logit (2 to 5 classes). Chosen by
hit rate on two holdout tasks every respondent saw and that were never used for
fitting (chance = 33%).

| | Seeker model (P(apply)) | Recruiter model (P(shortlist)) |
|---|---|---|
| Respondents used | 151 of 195 | 51 of 63 |
| Chosen model | Mixed logit | Conditional logit |
| Holdout hit rate | 0.56 | 0.61 |
| Attribute importance | salary 42%, location 23%, job type 21%, work mode 14% | main skill 63%, nice-to-have skill 17%, test result 10%, career stage 10% |

Recruiter part-worths (utility relative to "verified above the required level";
synthetic):

| Main skill evidence | | Nice-to-have skill | | Test result | |
|---|---|---|---|---|---|
| verified at | −0.00 | verified at or above | 0 | High (7-8 of 8) | 0 |
| verified below | −1.19 | listed, not verified | −0.30 | Moderate (5-6 of 8) | −0.62 |
| experience at | −1.28 | missing | −1.01 | | |
| experience below | −2.51 | | | | |
| not set | −2.82 | | | | |
| missing | −3.81 | | | | |

Career stage depends on the role: for a mid-level role 3 to 5 years of
experience adds +3.40 and a fresher +0.76; for an internship a fresher gets
−1.17. The chance is computed against a role-specific "neither" option.

### 5.6 IRT scoring of skill tests (ready, not yet active)

- **Question:** what ability do this person's answers show, on one scale across
  levels?
- **Model:** explanatory 2-parameter IRT with known guessing (1 in 4):
  P(correct) = 0.25 + 0.75 · sigmoid(a_type · (θ − b_level − g_type)).
  Because the LLM writes new questions every time, difficulty is explained by
  the question's level and type instead of per question.
- **Verified at level L** means the ability reaches the point where 5 of 8 at
  that level are expected correct. The 0 to 100 score is expected % correct on a
  reference test with every level and type, so it is comparable across levels.
- **Fusion:** for ranking, the experience prior is combined with the likelihood
  of the answers (Bayes), giving a level distribution.
- **Status:** it needs at least 200 real answers; there are 13, so no parameters
  are written and the 5-of-8 pass mark decides. Run
  `python -m ml.train_irt --db-url ...` later; it refuses to write below 200.

### 5.7 Text models (from the earlier ML work, reused)

- **Cross-encoder** (`ms-marco-MiniLM-L-6-v2` fine-tuned on Resume-JD Fit
  training pairs): reads resume and job text together and outputs P(match). For
  training the fit model, the training rows' text-fit scores come from 5
  cross-fitted copies (each scored by a cross-encoder that never saw that row),
  so the fit model does not learn to over-trust text fit.
- **BGE bi-encoder** (`BAAI/bge-base-en-v1.5`, 768 dimensions): embeds profiles
  and native jobs for vector retrieval.
- The older M0 to M5 pipeline (skill graph, DCN ranker, calibrator, bandit,
  roadmap planner) is documented in [`PROJECT_STATE.md`](PROJECT_STATE.md); of
  those, retrieval, the skill graph and the roadmap planner remain in use; the
  bandit (M4) is off.

### 5.8 Train equals serve

Every model input is computed by the same code in training and in the app
(`criteria_features.py`, `skill_evidence.py`, `irt.py`, the job-level text
format), so there is no hidden difference between what a model was trained on
and what it sees live. Models load once at server start in a background thread
(`RANKING_WARMUP=true`); the BGE job-level model takes about a minute on CPU.

---

## 6. Database (migration 0021)

Additive only: nothing is dropped, old columns are still written.

- `profiles`: graduation year and highest education (each with its source:
  resume or user), preferred job types, preferred work modes.
- `profile_skills`: experience in months (backfilled from years × 12), verified
  score, link to the test that verified it, failed-attempt counter for the
  two-strike rule.
- `skill_assessments`: score, correct count, question count, pass mark, passed,
  IRT ability estimate, scoring method.
- `job_skills`: required level.

The migration was rehearsed on a copy of the live database (upgrade, downgrade,
upgrade, with every table's checksum compared each time) before it was applied
to the live database, which was backed up first. Rollback steps are in
[`RANKING_OVERHAUL.md`](RANKING_OVERHAUL.md#6-cut-over-and-rollback).

---

## 7. Code map

| Area | Where |
|---|---|
| Recommendation feed | `backend/app/services/ranking/feed.py` |
| Native ranking (P(shortlist), bar) | `backend/app/services/ranking/native.py` |
| Adzuna ranking (P(fit) × P(apply)) | `backend/app/services/ranking/external.py` |
| Conjoint scoring / admin config / warm-up | `ranking/conjoint.py`, `ranking/config.py`, `ranking/warmup.py` |
| Shared features | `backend/app/services/criteria_features.py`, `skill_evidence.py` |
| Job level, experience prior, IRT | `backend/app/services/job_level.py`, `experience_prior.py`, `irt.py` |
| Skill test | `backend/app/services/assessment.py` |
| Adzuna search, country routing | `backend/app/services/live_jobs.py`, `ingest/adzuna_geo.py` |
| API | `backend/app/api/` (`recommendations.py`, `gap.py`, `employer.py`, `admin.py`, `profiles.py`, `jobs.py`) |
| Training scripts | `backend/ml/train_criteria_ranker.py`, `train_job_level.py`, `train_experience_prior.py`, `train_irt.py`, `conjoint_*.py`, `ce_crossfit.py` |
| Model files | `backend/ml/artifacts/` (checksums in `CHECKSUMS_ranking_overhaul.sha256`) |
| Frontend | `frontend/src/app/` (jobs, profile, recommendations, gap, hiring, admin), `frontend/src/components/match-breakdown.tsx` |
| Tests | `backend/tests/test_ranking_models.py` and the updated API tests |

---

## 8. Running it

```powershell
copy .env.example .env      # add Adzuna and LLM keys
docker compose up --build   # Postgres, backend (migrates on start), frontend
```

Frontend `http://localhost:3000`, API `http://localhost:8000/docs`.

The BGE job-level model weights (`backend/ml/artifacts/job_level_classifier_v1/model.safetensors`,
419 MB) are not in git. Copy them from a team member and check them against the
checksum file, or retrain with `python -m ml.train_job_level` (GPU recommended).
Without them the app falls back to the TF-IDF half and the regex rules.

---

## 9. What changed in this release (compared with `verify-skill`)

**Job seekers**
- Find Jobs is search-first; salaries in local currency; Adzuna searched in the
  right country; errors shown instead of empty lists; 25 s timeout.
- Profile: graduation year and education (filled from resume), career goals,
  skill experience in years + months with learned level bands, verified level
  and score shown separately.
- Skill test: 8 questions at one level, 5 to pass, upgrade and two-strike rules.
- AI Recommendations: strong matches only, platform and Adzuna sections, "Why
  this match".
- What-If simulator removed.

**Recruiters and admins**
- Required level per skill instead of importance weights.
- Applicants ranked by P(shortlist), skills split into verified / unverified /
  missing; posting What-If on required levels.
- Admin panel for the Adzuna ranking; legacy weights labelled; M4 off.

**ML**
- New: LightGBM fit model, job-level classifier, experience prior, recruiter and
  seeker conjoint models (synthetic data), IRT scoring (waiting for data).
- Removed from ranking: hand-written scoring formulas and the M4 bandit.

**Database:** migration 0021 (additive).

**Tests:** 45 new model tests; the API tests were updated for the new behaviour.
On a copy of the live data 422 of 426 backend tests pass; the 4 failures (skill
gap and roadmap API) fail on `verify-skill` as well.

---

## 10. Known limitations

- Both conjoint models use synthetic survey data until the real survey is run.
- The synthetic recruiter model penalises missing nice-to-haves and freshers on
  mid-level roles heavily; the per-job bar compensates, but the weights should be
  checked against real answers.
- Text fit generalises only moderately (test AUC 0.63), and "Good fit" is hard to
  separate from "Potential fit" (precision 0.33 against a 0.26 base rate).
- IRT scoring is inactive until 200 real answers exist.
- Adzuna gives only a snippet of each description, so education and experience
  requirements are often not visible to the fit model.

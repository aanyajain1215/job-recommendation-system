export type UserRole = "job_seeker" | "employer" | "admin";
export type EmploymentType = "full_time" | "part_time" | "contract" | "internship" | "temporary";
export type ExperienceLevel = "entry" | "mid" | "senior" | "lead" | "executive";
export type JobStatus = "draft" | "published" | "closed" | "archived";
export type ProficiencyLevel = "beginner" | "intermediate" | "advanced" | "expert";

export interface Skill {
  id: string;
  name: string;
  category?: string | null;
}

export interface ProfileSkillItem {
  skill_name: string;
  category?: string | null;
  /** Experience with this skill in months; null = "Experience not set". */
  experience_months?: number | null;
  /** Older field (years); sent as null when months are given or cleared. */
  years_of_experience?: number | null;
  /** Read-only: level implied by the experience (learned bands); null when not set. */
  experience_level?: ProficiencyLevel | null;
  /** Read-only legacy mirror of experience_level. */
  proficiency_level?: ProficiencyLevel | null;
  /** Read-only: latest MCQ-verified level and its 0-100 proficiency score. */
  assessed_proficiency_level?: ProficiencyLevel | null;
  verified_score?: number | null;
  verified_assessment_id?: string | null;
  assessed_at?: string | null;
  assessment_weaknesses?: string[] | null;
  source?: string | null;
}

export type EducationLevel = "high_school" | "diploma" | "bachelor" | "master" | "doctorate";
export type WorkModePref = "remote" | "hybrid" | "onsite";
export type JobTypePref = "full_time" | "part_time" | "internship" | "contract" | "temporary";
export type LevelBands = Record<string, { from_months: number; to_months: number | null }>;

export type EmploymentKind = "full_time" | "part_time" | "internship" | "freelance";

export interface ExperienceSummary {
  professional_years: number;
  internship_years: number;
  /** null = no dated roles; the stated total is used instead. */
  effective_years: number | null;
  overlap_removed_years: number;
  project_count: number;
  dated_entries: number;
  per_skill_years: Record<string, number>;
}

export interface EducationItem {
  degree: string;
  institution: string;
  field_of_study?: string | null;
  start_year?: number | null;
  end_year?: number | null;
  /** Legacy resume-parse rows store a single graduation `year` instead. */
  year?: number | null;
}

export interface ExperienceItem {
  title: string;
  company: string;
  location?: string | null;
  start_date?: string | null;
  end_date?: string | null;
  current?: boolean;
  description?: string | null;
  employment_type?: EmploymentKind | null;
  skills_used?: string[] | null;
}

export interface ResumeParseRow {
  id: string;
  original_filename?: string | null;
  parse_status: "parsing" | "parsed" | "failed" | string;
  parser_used?: string | null;
  created_at: string;
}

export interface ProfileDetail {
  id: string;
  user_id: string;
  first_name: string;
  last_name: string;
  headline?: string | null;
  bio?: string | null;
  location?: string | null;
  phone?: string | null;
  resume_url?: string | null;
  raw_resume_text?: string | null;
  parsed_resume_data?: Record<string, unknown> | null;
  years_of_experience?: number | null;
  education?: EducationItem[] | null;
  work_experience?: ExperienceItem[] | null;
  skills: ProfileSkillItem[];
  experience_summary?: ExperienceSummary | null;
  resumes?: ResumeParseRow[];
  created_at: string;
  updated_at: string;
  /** Career goals: roles wanted next, domains of interest, skills being learned. */
  target_roles?: string[] | null;
  career_interests?: string[] | null;
  learning_skills?: string[] | null;
  target_family?: string | null;
  /** Eligibility: auto-filled from the resume ("resume") or entered ("user"). */
  graduation_year?: number | null;
  graduation_year_source?: string | null;
  education_level?: EducationLevel | null;
  education_level_source?: string | null;
  career_stage?: "student_final" | "student_early" | "fresher" | "experienced" | "unknown" | null;
  /** Career-goal preferences used to rank live jobs. */
  preferred_locations?: string[] | null;
  expected_salary_min?: number | null;
  expected_salary_max?: number | null;
  expected_salary_currency?: string | null;
  preferred_employment_types?: JobTypePref[] | null;
  preferred_work_modes?: WorkModePref[] | null;
  experience_level_bands?: LevelBands | null;
}

export interface ProfileUpdatePayload {
  first_name?: string;
  last_name?: string;
  headline?: string | null;
  bio?: string | null;
  location?: string | null;
  phone?: string | null;
  years_of_experience?: number | null;
  skills?: ProfileSkillItem[];
  education?: EducationItem[];
  work_experience?: ExperienceItem[];
  target_roles?: string[];
  career_interests?: string[];
  learning_skills?: string[];
  /** 0 clears. */
  graduation_year?: number | null;
  /** "" clears. */
  education_level?: EducationLevel | "" | null;
  preferred_locations?: string[];
  expected_salary_min?: number | null;
  expected_salary_max?: number | null;
  expected_salary_currency?: string | null;
  preferred_employment_types?: JobTypePref[];
  preferred_work_modes?: WorkModePref[];
}

export interface CompanySummary {
  id: string;
  name: string;
  slug: string;
  location?: string | null;
  website?: string | null;
  is_verified: boolean;
}

/** Employer-facing company profile (richer than CompanySummary). */
export interface CompanyDetail {
  id: string;
  name: string;
  slug: string;
  description?: string | null;
  website?: string | null;
  location?: string | null;
  logo_url?: string | null;
  industry?: string | null;
  company_size?: string | null;
  is_verified: boolean;
  open_postings: number;
}

export interface ProfileSummary {
  id: string;
  first_name: string;
  last_name: string;
  headline?: string | null;
  location?: string | null;
  resume_url?: string | null;
  years_of_experience?: number | null;
}

export interface User {
  id: string;
  email: string;
  role: UserRole;
  is_active: boolean;
  is_verified: boolean;
  created_at: string;
  profile?: ProfileSummary | null;
  companies: CompanySummary[];
}

export interface AuthTokens {
  access_token: string;
  refresh_token: string;
  token_type: string;
}

export interface AuthResponse extends AuthTokens {
  user: User;
}

export interface RegisterPayload {
  email: string;
  password: string;
  role: "job_seeker" | "employer";
  first_name?: string;
  last_name?: string;
  company_name?: string;
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface JobSkillRequirement {
  skill_name: string;
  category?: string | null;
  is_required: boolean;
  /** Legacy; no longer used for ranking. */
  importance_weight: number;
  /** Level the employer requires; null = implied by the role's seniority. */
  required_proficiency?: ProficiencyLevel | null;
}

export interface JobSkillInput {
  skill_name: string;
  is_required?: boolean;
  importance_weight?: number;
  required_proficiency?: ProficiencyLevel | null;
}

export interface JobCreatePayload {
  company_id?: string;
  title: string;
  description: string;
  requirements?: string;
  employment_type: EmploymentType;
  experience_level: ExperienceLevel;
  location: string;
  is_remote: boolean;
  salary_min?: number | null;
  salary_max?: number | null;
  salary_currency?: string;
  skills?: JobSkillInput[];
}

/** PUT /jobs/{id} — every field optional (omitted = unchanged). */
export interface JobUpdatePayload {
  title?: string;
  description?: string;
  requirements?: string;
  employment_type?: EmploymentType;
  experience_level?: ExperienceLevel;
  location?: string;
  is_remote?: boolean;
  salary_min?: number | null;
  salary_max?: number | null;
  salary_currency?: string;
  status?: JobStatus;
  skills?: JobSkillInput[];
  /** Canonical family name; "" clears it. */
  family?: string;
}

/** Seeker-vs-job skill comparison (present when logged in). */
export interface SkillGapSummary {
  matched: string[];
  learning: string[];
  transferable: string[];
  missing_required: string[];
  missing_preferred: string[];
  required_total: number;
  required_covered: number;
}

export interface JobDetail {
  id: string;
  /** Null for transient live listings (Adzuna) — they have no DB row. */
  company_id?: string | null;
  /** Null for transient live listings (Adzuna) — they have no DB row. */
  posted_by_user_id?: string | null;
  /** "native" = posted on this platform; "adzuna" = fetched live at query time. */
  source?: string;
  title: string;
  description: string;
  requirements?: string | null;
  employment_type: EmploymentType;
  experience_level: ExperienceLevel;
  location: string;
  is_remote: boolean;
  salary_min?: number | null;
  salary_max?: number | null;
  salary_currency: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  company: CompanySummary;
  skills: JobSkillRequirement[];
  applicant_count: number;
  relevance_score?: number | null;
  snippet?: string | null;
  /** Canonical job-family name (plan §5). */
  family?: string | null;
  /** §14 "Powered by: <project> — <band>" (only surfaced at Moderate+). */
  project_relevance?: string | null;
  /**
   * Live external posting (Adzuna /details/<id> or the employer's page).
   * Absent/null for native in-app postings → Apply stays internal.
   */
  external_url?: string | null;
  /** Your skill gap for this job (search, AI search, recommendations). */
  skill_gap?: SkillGapSummary | null;
  /** Set when an admin removed the posting (employer cannot republish). */
  moderation_removed_at?: string | null;
  moderation_note?: string | null;
  /** Distinct users with an open report (employer listing only). */
  open_reports?: number | null;
}

/** Outcome of the live Adzuna leg of a search (shown so a provider failure
 * is never mistaken for "no jobs"). */
export type LiveStatus = "ok" | "no_results" | "unavailable" | "rejected" | "not_configured" | "skipped";

export interface JobListResponse {
  items: JobDetail[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  live_status?: LiveStatus;
  live_message?: string | null;
}

/** §12 explanation contract — components verbatim from the deterministic scorer. */
export interface ExplanationContract {
  summary: string;
  components: Record<string, number>;
  contributions: Record<string, number>;
  strengths?: string[];
  concerns?: string[];
  recommended_action?: string;
  /** Phase 3 rerank note (e.g. ranklet delta), never a score itself. */
  delta_note?: string | null;
}

export interface RecommendationItem {
  recommendation_id?: string | null;
  job: JobDetail;
  match_score: number;
  skill_match_score: number;
  /** Resume-job text fit (cross-encoder) %; null for platform jobs, which are ranked on skill evidence. */
  content_similarity_score: number | null;
  matched_skills: string[];
  missing_skills: string[];
  match_reasons: string[];
  explanation?: ExplanationContract | null;
  readiness?: Readiness | null;
  /** Label shown instead of a raw %: top (2x+ average apply rate) | strong (above average) | possible. */
  match_tier?: "top" | "strong" | "possible" | null;
  family?: string | null;
  /** Ranking strategy that produced this item (deterministic | ltr_blend | ltr_full). */
  strategy?: string;
  /** Learned model version when the strategy used one (e.g. "ranklet v1"). */
  model_version?: string | null;
  /** Exploration propensity for this slot (1.0 = always shown; logged for IPS). */
  propensity?: number | null;
  /** Which learned ranking produced the item. */
  source_group?: "native" | "adzuna" | null;
  /** native: recruiter-model suitability; adzuna: criteria fit x preferences. */
  ranking?: NativeSuitability | ExternalRanking | null;
}

/** One required / nice-to-have skill of a platform job, against the candidate's evidence. */
export interface SuitabilitySkill {
  skill: string;
  required: boolean;
  required_level: ProficiencyLevel;
  has_skill: boolean;
  verified_level: ProficiencyLevel | null;
  verified_score: number | null;
  experience_months: number | null;
  experience_level: ProficiencyLevel | null;
  /** Most likely evidence category, e.g. verified_at, exp_below, missing. */
  category: string;
  category_probs: Record<string, number>;
  /** Utility points this skill adds or removes. */
  contribution: number;
}

/** Recruiter-model suitability: the same object the candidate and the employer see. */
export interface NativeSuitability {
  score: number;
  p_shortlist: number;
  context: "internship" | "entry" | "mid";
  stage: string;
  verified_skills: SuitabilitySkill[];
  unverified_skills: SuitabilitySkill[];
  missing_skills: SuitabilitySkill[];
  stage_contribution: number;
  model: string;
  provenance: string | null;
  /** Bar for a strong match on this job: the chance of a candidate with every required
   *  skill verified at exactly the required level (same model, same career stage). */
  reference_p_shortlist?: number | null;
  reference_score?: number | null;
  strong?: boolean;
}

/** External (Adzuna) job ranking: P(fit) on the agreed criteria x P(apply) on preferences. */
/** Admin: multipliers on the learned external-ranking criteria (1 = as learned, 0 = off). */
export interface ExternalRankingConfig {
  fit_multipliers: Record<string, number>;
  preference_multipliers: Record<string, number>;
  use_preference: boolean;
  strong_fit_threshold: number | null;
}

export interface RankingConfigResponse {
  config: ExternalRankingConfig;
  defaults: ExternalRankingConfig;
  fit_criteria: string[];
  preference_criteria: string[];
  max_multiplier: number;
  criteria_ranker_available: boolean;
  learned: {
    model?: string | null;
    version?: string | null;
    importance_by_criterion: Record<string, number> | null;
    strong_match_threshold: number | null;
    test_metrics: Record<string, number> | null;
  } | null;
  preference_model_provenance: string | null;
}

export interface ExternalRanking {
  p_fit: number | null;
  p_apply: number | null;
  match: number;
  strong: boolean;
  /** Logit points per criterion (skills, education, experience, ...). */
  fit_by_criterion: Record<string, number>;
  preference_terms: Record<string, number>;
  text_fit: number | null;
  matched_skills: string[];
  missing_skills: string[];
  notes: string[];
}

export interface RecommendationFeedResponse {
  items: RecommendationItem[];
  total: number;
  profile_completeness_score: number;
  recommendation_type: "content_based" | "cold_start";
  recommendation_strategy: string;
  /** Phase 3: actual rerank strategy + model version behind this feed. */
  strategy?: string;
  model_version?: string | null;
  /** Notes about the feed (data provenance, live-search problems). */
  personalization_note?: string | null;
  native_count?: number;
  external_count?: number;
  live_status?: LiveStatus;
}

export type ApplicationStatus =
  | "applied"
  | "viewed"
  | "shortlisted"
  | "interview"
  | "rejected"
  | "offer"
  | "hired"
  | "saved";

export interface ApplicationStats {
  total_applied: number;
  applied: number;
  viewed: number;
  shortlisted: number;
  interview: number;
  rejected: number;
  offer: number;
  /** Phase 5: terminal success stage — the seeker was actually hired. */
  hired?: number;
  /** Phase 4: saved-later count (plan §19 /saved). */
  saved?: number;
  /** Phase 4: required skills across successful applications (§18). */
  successful_skills?: string[];
  /** Phase 4: "… a historical observation, not a causal claim." (§18). */
  observation_note?: string;
}

export interface ApplicationItem {
  id: string;
  job_id: string;
  user_id: string;
  status: ApplicationStatus;
  cover_note?: string | null;
  resume_url_snapshot?: string | null;
  applied_at: string;
  created_at?: string;
  updated_at: string;
  job?: JobDetail | null;
}

// ---------------- E1: employer applicant pipeline ---------------- //

export interface ApplicantProfile {
  id: string;
  user_id: string;
  first_name: string;
  last_name: string;
  headline?: string | null;
  location?: string | null;
  phone?: string | null;
  resume_url?: string | null;
  years_of_experience?: number | null;
}

/** Applicant row as the employer sees it (adds profile + contact). */
export interface EmployerApplication {
  id: string;
  job_id: string;
  user_id: string;
  status: ApplicationStatus;
  cover_note?: string | null;
  resume_url_snapshot?: string | null;
  applied_at: string;
  created_at?: string;
  updated_at: string;
  applicant?: ApplicantProfile | null;
  user_email?: string | null;
}

export interface PipelineCounts {
  applied: number;
  viewed: number;
  shortlisted: number;
  interview: number;
  rejected: number;
  offer: number;
  /** Terminal success stage (Phase 5). */
  hired?: number;
  saved: number;
}

export interface PostingPipeline {
  job_id: string;
  title: string;
  status: JobStatus;
  total: number;
  counts: PipelineCounts;
  recent_7d: number;
  days_open: number;
  applications_per_day: number;
}

// ---------------- E2: reverse talent match ---------------- //

export interface TalentCandidate {
  application_id: string;
  profile_id?: string | null;
  name: string;
  headline?: string | null;
  location?: string | null;
  years_of_experience?: number | null;
  resume_url?: string | null;
  email?: string | null;
  status: ApplicationStatus;
  applied_at: string;
  /** 100 x P(shortlist) from the recruiter model: the same number the candidate sees. */
  fit_score: number;
  /** Per skill: probability (0-100) of the most likely evidence category. */
  components: Record<string, number>;
  matched_skills: string[];
  missing_required: string[];
  transferable: string[];
  /** Verified / unverified / missing skills against the levels this posting requires. */
  suitability?: NativeSuitability | null;
}

export interface PostingTalent {
  job_id: string;
  title: string;
  total_applicants: number;
  scored: number;
  job_skills: string[];
  candidates: TalentCandidate[];
}

// ---------------- E3: posting insights ---------------- //

export interface JdCheck {
  label: string;
  ok: boolean;
  detail: string;
}

export interface JdHealth {
  /** 0-100, share of checks passed. */
  score: number;
  checks: JdCheck[];
}

export interface SalaryBenchmark {
  family?: string | null;
  peer_jobs: number;
  median_min_usd?: number | null;
  median_max_usd?: number | null;
  /** Where this posting's midpoint sits among peer midpoints (0-100). */
  midpoint_percentile?: number | null;
  /** Share of peers that are remote (0-1). */
  remote_share?: number | null;
}

export interface SkillMarketRow {
  skill: string;
  /** Demand: live published jobs requiring the skill. */
  jobs_requiring: number;
  /** Supply: profiles holding it — AGGREGATE only, never who holds it. */
  seekers_holding: number;
  /** demand - supply; positive = scarce. */
  gap: number;
}

export interface PostingInsights {
  job_id: string;
  title: string;
  jd_health: JdHealth;
  benchmark?: SalaryBenchmark | null;
  required_skill_market: SkillMarketRow[];
  family_top_demand: SkillMarketRow[];
}

// ---------------- E4: performance analytics ---------------- //

export interface DailyApplications {
  /** ISO date (YYYY-MM-DD). */
  date: string;
  count: number;
}

export interface StageConversion {
  /** % of applicants that reached each rung (0-100). */
  viewed_rate: number;
  shortlist_rate: number;
  interview_rate: number;
  offer_rate: number;
  rejection_rate: number;
}

export interface PostingPerformance {
  job_id: string;
  title: string;
  total: number;
  /** Daily counts for the last 30 days, zero-filled. */
  series: DailyApplications[];
  conversion: StageConversion;
  recent_7d: number;
  days_since_last_application?: number | null;
  /** Avg days from apply → latest stage change, over moved candidates. */
  avg_days_to_last_move?: number | null;
  health: "idle" | "hot" | "steady" | "stale";
}

// ---------------- E5: what-if relaxer ---------------- //

export interface WhatIfRequest {
  /** Canonical required-skill names to un-require. */
  drop_required_skills?: string[];
  /** Skill name -> level to require instead. */
  required_levels?: Record<string, ProficiencyLevel>;
  experience_level?: ExperienceLevel | null;
  is_remote?: boolean | null;
  salary_min?: number | null;
  salary_max?: number | null;
}

export interface SkillRelaxOption {
  skill: string;
  reach_if_dropped: number;
  /** reach_if_dropped - baseline reach (>= 0). */
  gain: number;
}

export interface WhatIfResult {
  job_id: string;
  title: string;
  applied: WhatIfRequest;
  /** Aggregate market reach: profiles holding every required skill. */
  reach_before: number;
  reach_after: number;
  total_seekers: number;
  /** Own applicants only. */
  applicants_scored: number;
  avg_fit_before?: number | null;
  avg_fit_after?: number | null;
  jd_health_before: number;
  jd_health_after: number;
  drop_options: SkillRelaxOption[];
  effects: string[];
}

// ---------------- Phase 2: Gap · Roadmap · Simulator · Careers ---------------- //

export type Readiness = { value: number; band: "low" | "medium" | "high" };

export type GapStatus = "STRONG" | "PARTIAL" | "TRANSFERABLE" | "MISSING";

export interface GapClassItem {
  skill: string;
  status: GapStatus;
  evidence: {
    reason?: string;
    proficiency?: string | null;
    years?: number | null;
    transfer_similarity?: number;
    via_skill?: string;
    [key: string]: unknown;
  };
}

export interface GapResponse {
  job_id: string;
  job_title: string;
  match_score: number;
  gap_score: number;
  readiness: Readiness;
  classes: GapClassItem[];
  counts: { strong: number; partial: number; transferable: number; missing: number };
  missing_required: string[];
  weakest_link: string | null;
  reasons: string[];
  proficiency_gaps?: {
    skill: string;
    claimed: string | null;
    assessed: string | null;
    expected: string;
    verified: boolean;
    reason: string;
    weaknesses: string[];
  }[];
  experience?: {
    required_min_years: number;
    effective_years: number;
    professional_years: number;
    internship_years: number;
    project_count: number;
    source: string;
    gap_years: number;
  } | null;
  /** Platform jobs: recruiter-model breakdown; match_score is then 100 x P(shortlist). */
  suitability?: NativeSuitability | null;
  /** External (Adzuna) jobs: criteria fit x preference, the same score the feed shows. */
  external_ranking?: ExternalRanking | null;
}

export interface RoadmapStep {
  seq: number;
  kind: "skill" | "project";
  title: string;
  skill: string | null;
  category: string | null;
  est_hours: number;
  rationale: Record<string, unknown>;
  /** Row UUID of the persisted CareerPathStep (null when no family anchor). */
  id?: string | null;
  /** Completion state persisted in the DB (never clobbered by re-reads). */
  done?: boolean;
}

export interface RoadmapPhase {
  label: string;
  est_hours: number;
  steps: RoadmapStep[];
}

export interface RoadmapResponse {
  id: string | null;
  job_id: string;
  job_title: string;
  steps: RoadmapStep[];
  phases: RoadmapPhase[];
  candidates: string[];
  effort_band: "low" | "medium" | "high";
  total_hours: number;
  readiness_before: Readiness;
  readiness_after: Readiness;
  summary: string;
}

export interface StepCompleteResponse {
  step_id: string;
  path_id: string;
  seq: number;
  done_at: string;
  path_status: string;
  steps_done: number;
  steps_total: number;
}

export interface FamilySuggestion {
  family_id: string;
  family: string;
  affinity: number;
  overlap: number;
  semantic: number;
  core_skill_count: number;
  matched_count: number;
  transfer_count: number;
  explanation: {
    top_skills: string[];
    transfer_count: number;
    nearest_edge: { from: string; to: string; relation: string } | null;
    note: string;
  };
}

export interface DiscoverResponse {
  threshold: number;
  target_family: string | null;
  suggestions: FamilySuggestion[];
  presets: FamilySuggestion[];
  explored: number;
}

// ---------------- Phase 4: Feedback · Preferences · NL · Resume · Projects ---------------- //

export type FeedbackReason =
  | "relevant"
  | "not_relevant"
  | "already_applied"
  | "not_interested"
  | "too_difficult"
  | "location_issue"
  | "salary_issue"
  | "other";

export interface FeedbackPayload {
  job_id: string;
  reason: FeedbackReason;
  note?: string;
  recommendation_id?: string | null;
}

export interface FeedbackResponse {
  id: string;
  job_id: string;
  reason: FeedbackReason;
  note?: string | null;
  created_at?: string | null;
  /** What the M4 update did to your weights (never a score itself). */
  personalization_note?: string | null;
}

/** One bar in Settings → "Your preferences" (§16). */
export interface WeightBar {
  component: string;
  label: string;
  weight: number;
  global_weight: number;
}

export interface WeightHistoryEntry {
  component: string;
  delta: number;
  weight: number;
  reason: string;
  at: string;
}

export interface AffinityEntry {
  skill: string;
  score: number;
}

export interface PreferenceState {
  weights: WeightBar[];
  n_events: number;
  shrinkage: number;
  updated_at?: string | null;
  history: WeightHistoryEntry[];
  affinities: AffinityEntry[];
  personalization_note?: string | null;
}

/** §17 NL search response — parsed filters are echoed as editable chips. */
export interface JobNlResponse {
  items: JobDetail[];
  total: number;
  mode: "llm" | "fts";
  parsed_filters: Record<string, unknown>;
  q: string;
  live_status?: LiveStatus;
  live_message?: string | null;
}

export interface AtsCheck {
  name: string;
  status: "PASS" | "WARN" | "FAIL";
  detail: string;
}

export interface ResumeOptimizeResponse {
  job_id: string;
  job_title: string;
  ats: {
    checks: AtsCheck[];
    ats_score: number;
    missing_keywords: string[];
    weak_evidence: string[];
    keyword_coverage: number;
    quantified_bullet_pct: number;
    bullet_count: number;
  };
  suggestions: {
    bullet: string;
    issues: string[];
    rewrite: string;
    status: string;
  }[];
  violations_dropped: number;
  llm_used: boolean;
  disclaimer: string;
}

export type ProjectBand = "Very high" | "High" | "Moderate" | "Low";

export interface ProjectMapItem {
  project_id: string | null;
  title: string;
  score: number;
  band: ProjectBand;
  matched_skills: string[];
}

export interface ProjectMapResponse {
  job_id: string;
  job_title: string;
  items: ProjectMapItem[];
  best?: ProjectMapItem | null;
  powered_by?: string | null;
}

export interface FamilyBenefit {
  family: string;
  score: number;
  band: ProjectBand;
}

export interface ProjectBenefitItem {
  project_id: string;
  title: string;
  benefits: FamilyBenefit[];
}

export interface ProjectBenefitsResponse {
  items: ProjectBenefitItem[];
}

// ---------------- Phase 5: Admin · M5 Onboarding ---------------- //

export interface AdminOverview {
  generated_at: string;
  users: {
    total: number;
    active: number;
    job_seekers: number;
    employers: number;
    admins: number;
    new_last_7d: number;
    deactivated: number;
    /** Live usage: refreshed on authenticated requests. */
    online_now: number;
    active_today: number;
    active_week: number;
    active_month: number;
  };
  profiles: { total: number; with_resume: number };
  companies: {
    total: number;
    verified: number;
    unverified: number;
    active_owners: number;
    with_published_jobs: number;
    new_last_7d: number;
  };
  jobs: {
    total: number;
    published: number;
    draft: number;
    closed: number;
    archived: number;
    new_last_7d: number;
  };
  applications: {
    total: number;
    last_7d: number;
    by_status: Record<string, number>;
    hires: number;
    job_seekers_hired: number;
    offers: number;
    hires_last_30d: number;
    applicants: number;
    employers_with_hires: number;
    hire_rate: number;
  };
  moderation: {
    open_flags: number;
    high_severity_flags: number;
    flagged_jobs: number;
    flagged_companies: number;
    flagged_users: number;
    resolved_last_7d: number;
    /** Listings with at least one open user report. */
    user_reported_jobs?: number;
    /** Listings reported by >= multi_report_threshold different users. */
    multi_reported_jobs?: number;
    multi_report_threshold?: number;
    /** Postings currently taken down by moderation. */
    removed_jobs?: number;
  };
  skills: { total: number; embedded: number };
  llm: {
    calls: number;
    prompt_tokens: number;
    completion_tokens: number;
    flagged: number;
    last_7d: number;
  };
  parse_failures: { failed: number; stuck: number };
}

export interface AdminUserProfile {
  first_name: string;
  last_name: string;
  headline?: string | null;
  location?: string | null;
  years_of_experience?: number | null;
}

export interface AdminUserItem {
  id: string;
  email: string;
  role: UserRole;
  is_active: boolean;
  is_verified: boolean;
  created_at: string | null;
  last_active_at?: string | null;
  profile?: AdminUserProfile | null;
  companies: number;
  applications: number;
  /** Applications that reached the terminal HIRED stage. */
  hired: number;
  /** Open flags against this account, its companies or its postings. */
  open_flags: number;
}

export interface AdminUsersResponse {
  items: AdminUserItem[];
  total: number;
  page: number;
  limit: number;
  total_pages: number;
}

export interface AdminJobItem {
  id: string;
  title: string;
  company_name: string;
  location: string;
  is_remote: boolean;
  employment_type: EmploymentType;
  experience_level: ExperienceLevel;
  status: JobStatus;
  source: string;
  applicants: number;
  created_at: string | null;
}

export interface AdminJobsResponse {
  items: AdminJobItem[];
  total: number;
  page: number;
  limit: number;
  total_pages: number;
}

// ---------------- Phase 5: Admin · employer oversight + trust & safety ---------------- //

export type FlagTargetType = "job" | "company" | "user";
export type FlagSeverity = "low" | "medium" | "high";
export type FlagStatus = "open" | "resolved" | "dismissed";

export interface AdminEmployerOwner {
  id: string;
  email: string;
  is_active: boolean;
  is_verified: boolean;
  last_active_at: string | null;
}

export interface AdminEmployerItem {
  id: string;
  name: string;
  slug: string;
  industry?: string | null;
  location?: string | null;
  website?: string | null;
  is_verified: boolean;
  created_at: string | null;
  owner: AdminEmployerOwner;
  postings: { total: number; published: number; last_7d: number };
  applications: number;
  hires: number;
  open_flags: number;
  flagged_jobs: number;
  risk_score: number;
  risk_reasons: string[];
}

export interface AdminEmployersResponse {
  items: AdminEmployerItem[];
  total: number;
  page: number;
  limit: number;
  total_pages: number;
}

export interface AdminFlagItem {
  id: string;
  target_type: FlagTargetType;
  target_id: string;
  target_label: string | null;
  reason: string;
  details: string | null;
  severity: FlagSeverity;
  status: FlagStatus;
  created_at: string | null;
  resolved_at: string | null;
  resolution_note: string | null;
  created_by: string | null;
  resolved_by: string | null;
}

export interface AdminFlagsResponse {
  items: AdminFlagItem[];
  counts: Record<string, number>;
  total: number;
}

export interface AdminSuspiciousJob {
  id: string;
  title: string;
  status: JobStatus;
  source: string;
  location: string;
  is_remote: boolean;
  salary_min?: number | null;
  salary_max?: number | null;
  salary_currency?: string | null;
  created_at: string | null;
  applicants: number;
  skills: number;
  open_flags: number;
  company: { id: string; name: string; is_verified: boolean };
  owner: { id: string; email: string; is_active: boolean };
  risk_score: number;
  risk_reasons: string[];
}

export interface AdminSuspiciousJobsResponse {
  threshold: number;
  scanned: number;
  items: AdminSuspiciousJob[];
}

export interface AdminSuspiciousEmployersResponse {
  threshold: number;
  scanned: number;
  items: AdminEmployerItem[];
}

export interface AdminSkillItem {
  id: string;
  name: string;
  category?: string | null;
  profiles: number;
  jobs: number;
  aliases: number;
  has_embedding: boolean;
}

export interface AdminSkillsResponse {
  total_skills: number;
  items: AdminSkillItem[];
}

export interface MergeCount {
  moved: number;
  deduped?: number;
  dropped?: number;
  skipped?: number;
}

export interface MergeReport {
  status: string;
  source: { id: string; name: string };
  target: { id: string; name: string };
  profile_skills: MergeCount;
  job_skills: MergeCount;
  skill_aliases: MergeCount;
  skill_edges: MergeCount;
  skill_affinities: MergeCount;
  embedding_refreshed: boolean;
}

export interface DuplicateJobRef {
  id: string;
  title: string;
  location?: string | null;
  skills: number;
}

export interface DuplicatePair {
  cosine: number;
  title_similarity: number;
  job_a: DuplicateJobRef;
  job_b: DuplicateJobRef;
  suggested_survivor_id: string;
  suggested_retire_id: string;
}

export interface DuplicatesResponse {
  threshold: number;
  title_similarity_min: number;
  jobs_examined: number;
  pairs: DuplicatePair[];
}

export interface LlmUsageTotals {
  calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  cache_hits: number;
  flagged: number;
  avg_latency_ms: number;
  estimated_cost_usd: number | null;
}

export interface LlmUsageResponse {
  totals: LlmUsageTotals;
  by_route: {
    route: string;
    calls: number;
    prompt_tokens: number;
    completion_tokens: number;
    avg_latency_ms: number;
    flagged: number;
  }[];
  by_model: {
    provider: string;
    model: string;
    calls: number;
    prompt_tokens: number;
    completion_tokens: number;
    estimated_cost_usd: number | null;
  }[];
  recent: {
    id: string;
    route: string;
    provider: string;
    model: string;
    prompt_tokens: number;
    completion_tokens: number;
    latency_ms: number;
    cached: boolean;
    flagged: boolean;
    created_at: string | null;
  }[];
  llm_enabled: boolean;
}

export interface ParseFailureItem {
  id: string;
  profile_id: string;
  original_filename?: string | null;
  parse_status: string;
  parser_used?: string | null;
  stuck: boolean;
  created_at: string | null;
}

export interface ParseFailuresResponse {
  items: ParseFailureItem[];
  stuck_after_minutes: number;
}

export interface AdminWeightBar {
  component: string;
  label: string;
  weight: number;
  default: number;
}

export interface AdminConfigResponse {
  weights: AdminWeightBar[];
  source: "system_config" | "defaults";
  sum: number;
  llm: {
    enabled: boolean;
    provider: string;
    model: string;
    has_api_key: boolean;
    kill_switch: string;
  };
  m4: { learning_rate: number; bounds: number[]; shrinkage_k: number };
}

export interface ConfigSaveResponse {
  status: string;
  source: string;
  weights: Record<string, number>;
  sum: number;
}

export interface ModelRegistryItem {
  id: string;
  name: string;
  version: string;
  artifact_path: string;
  artifact_exists: boolean;
  metrics: Record<string, unknown>;
  active: boolean;
  trained_at: string | null;
}

export interface OnboardingPairOption {
  label: string;
  blurb: string;
  shape: Record<string, number>;
}

export interface OnboardingPair {
  index: number;
  question: string;
  a: OnboardingPairOption;
  b: OnboardingPairOption;
}

export interface OnboardingPairsResponse {
  pairs: OnboardingPair[];
  components: { component: string; label: string }[];
  note: string;
}

// ---------------- Adaptive (multi-option) onboarding ---------------- //

export interface OnboardingQuestion {
  index: number;
  question: string;
  a: OnboardingPairOption;
  b: OnboardingPairOption;
  c: OnboardingPairOption;
}

export interface OnboardingWeightPreview {
  component: string;
  label: string;
  weight: number;
}

export interface OnboardingFlowResponse {
  question: OnboardingQuestion | null;
  components: { component: string; label: string }[];
  preview_weights: OnboardingWeightPreview[];
  answered: number;
  remaining: number;
  min_questions: number;
  max_questions: number;
  note: string;
}

export interface OnboardingAnswer {
  index: number;
  chosen: "a" | "b" | "c";
}

export interface OnboardingCompletePayload {
  choices?: { pair_index: number; chosen: "a" | "b" }[];
  answers?: OnboardingAnswer[];
  target_family?: string;
}

export interface OnboardingCompleteResponse {
  weights: { component: string; label: string; weight: number }[];
  target_family: string | null;
  message: string;
}

export interface ApplicationStatusHistoryItem {
  id: string;
  application_id: string;
  previous_status: ApplicationStatus | null;
  new_status: ApplicationStatus;
  changed_by_user_id: string | null;
  reason: string | null;
  changed_at: string;
}

export interface RecommendationEventPayload {
  recommendation_id: string;
  event_type: 'generated' | 'served' | 'impression' | 'clicked' | 'dismissed' | 'saved' | 'applied';
  rank?: number;
}

// ---------------- Career Copilot (agent chat + long-term memory) ---------------- //

export type CopilotMode = "llm" | "fallback" | "assessment";

export interface CopilotStatus {
  mode: CopilotMode;
  provider: string | null;
  model: string | null;
  tools: string[];
}

/** One tool call the agent made during a turn. */
export interface CopilotTrace {
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  ms: number;
  /** True when the tool changed the user's data (save job, remember, ...). */
  writes: boolean;
  error: string | null;
}

export interface CopilotJobCard {
  type: "job";
  id: string;
  title: string;
  company: string | null;
  location: string;
  is_remote: boolean;
  salary: string | null;
  source: string;
  url: string | null;
  experience_level: string | null;
  /** Calibrated ML match % (recommendations only; search results carry none). */
  match_score: number | null;
  match_tier: "top" | "strong" | "possible" | null;
  /** Share of the job's required skills the seeker has. */
  skill_match: number | null;
  skill_gap: SkillGapSummary | null;
  reasons: string[];
}

export interface CopilotDirectionGapCard {
  type: "direction_gap";
  target: string;
  jobs_analyzed: number;
  readiness: number | null;
  skills: { skill: string; share: number; status: "have" | "learning" | "transferable" | "missing" }[];
}

export interface CopilotGapCard {
  type: "gap";
  job_id: string;
  title: string;
  match_score?: number | null;
  match_tier?: "top" | "strong" | "possible" | null;
  formula_match_score?: number | null;
  skill_gap_score?: number | null;
  /** Not sent by this backend; kept for the shared renderer. */
  readiness?: Readiness | number | null;
  counts?: Partial<Record<"strong" | "partial" | "transferable" | "missing", number>> | null;
  missing_required_skills?: string[];
  have_skills?: string[];
  learning_skills?: string[];
  transferable_skills?: string[];
  weakest_link?: string | null;
  skills?: { skill: string; status: string }[];
  reasons?: string[];
  note?: string | null;
}

export interface CopilotApplicationsCard {
  type: "applications";
  items: { job_id: string; title: string; company: string; status: string; updated: string | null }[];
}

export interface CopilotResumeCard {
  type: "resume";
  job_id: string;
  job_title: string;
  ats: Record<string, unknown>;
  suggestions: Record<string, unknown>[];
  llm_used: boolean;
  disclaimer: string | null;
}

export interface CopilotAssessmentCard {
  type: "assessment_question" | "assessment_result";
  assessment_id: string;
  skill: string | null;
  status: string;
  claimed_level: string | null;
  question_number: number;
  total_questions: number;
  question?: string;
  question_type?: string;
  /** "Basics" / "Find the output" / "Tricky concept" / "Pick the right code". */
  question_label?: string;
  difficulty?: string;
  /** The four answer options, shown as A-D. */
  options?: string[];
  correct_count?: number;
  last_correct?: boolean;
  last_chosen?: string;
  last_answer?: string;
  assessed_level?: string | null;
  /** The single level every question of this test is asked at. */
  level?: string;
  /** "claimed" = at the claimed level, "upgrade" = a harder test, "lower" = below the claim. */
  test_kind?: "claimed" | "upgrade" | "lower";
  /** For an upgraded test: the level the user is moving up from. */
  upgraded_from?: string | null;
  /** Verified level of the skill when this test started. */
  verified_before?: string | null;
  /** One sentence telling the user which level this test is at (and why). */
  level_note?: string;
  /** Result only: how the verified level changed. */
  level_change?: "up" | "down" | "same" | "new";
  outcome_note?: string;
  passed?: boolean;
  pass_score?: number;
  /** Harder level offered after a very high score (reply "yes" to start it). */
  upgrade_to?: string | null;
  score?: number | null;
  weaknesses?: string[];
  last_score?: number | null;
  last_feedback?: string | null;
  per_question?: {
    seq: number;
    type: string;
    label?: string;
    difficulty: string;
    score: number | null;
    correct?: boolean;
    topic?: string | null;
    chosen?: string | null;
    answer?: string | null;
  }[];
}

export type CopilotCard =
  | CopilotAssessmentCard
  | CopilotJobCard
  | CopilotDirectionGapCard
  | CopilotGapCard
  | CopilotApplicationsCard
  | CopilotResumeCard;

export interface CopilotChatResponse {
  conversation_id: string;
  message_id: string;
  reply: string;
  /** May contain card types this UI doesn't know yet — they are ignored. */
  cards: CopilotCard[];
  trace: CopilotTrace[];
  mode: CopilotMode;
  memories_used: string[];
  model: string | null;
}

export interface CopilotConversationSummary {
  id: string;
  title: string;
  updated_at: string;
  created_at: string;
}

export interface CopilotMessageMeta {
  cards?: CopilotCard[];
  trace?: CopilotTrace[];
  mode?: CopilotMode;
  model?: string | null;
  memories_used?: string[];
  shown?: unknown;
}

export interface CopilotMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  meta: CopilotMessageMeta | null;
}

export interface CopilotConversation extends CopilotConversationSummary {
  summary: string | null;
  messages: CopilotMessage[];
}

export type CopilotMemoryKind = "preference" | "dealbreaker" | "goal" | "fact";

export interface CopilotMemory {
  id: string;
  kind: CopilotMemoryKind;
  content: string;
  source: "chat" | "tool" | "user";
  updated_at: string;
}

// ---------------- Trust & safety: user reports on listings ---------------- //

export type JobReportReason =
  | "fake_or_scam"
  | "asks_for_payment"
  | "misleading"
  | "already_filled"
  | "duplicate_or_spam"
  | "offensive"
  | "other";

export interface JobReportStatus {
  reported: boolean;
  created?: boolean;
  reason: string | null;
}

export interface AdminReportedJobReport {
  id: string;
  reason: string;
  details: string | null;
  severity: "low" | "medium" | "high";
  status: "open" | "resolved" | "dismissed";
  created_at: string | null;
  created_by: string | null;
  resolution_note: string | null;
}

export interface AdminReportedJob {
  job_id: string;
  title: string;
  exists: boolean;
  status: string | null;
  source: string | null;
  location: string | null;
  removed_at: string | null;
  removal_note: string | null;
  applicants: number;
  company: { id: string; name: string; is_verified: boolean } | null;
  owner: { id: string; email: string; is_active: boolean } | null;
  /** Distinct users with an open report. */
  reporters: number;
  open_reports: number;
  total_reports: number;
  multi_reported: boolean;
  reasons: { reason: string; count: number }[];
  first_reported_at: string | null;
  last_reported_at: string | null;
  reports: AdminReportedJobReport[];
  risk_score: number;
  risk_reasons: string[];
}

export interface AdminReportedJobsResponse {
  multi_report_threshold: number;
  total: number;
  multi_reported: number;
  items: AdminReportedJob[];
}

// ---------------- Employer hiring overview ---------------- //

export interface EmployerOverview {
  total_applicants: number;
  new_7d: number;
  counts: PipelineCounts;
  /** % of all applicants that reached each stage. */
  conversion: { shortlisted: number; interview: number; offer: number; hired: number };
  waiting_review: number;
  needs_review: {
    application_id: string;
    job_id: string;
    job_title: string;
    candidate_name: string;
    headline: string | null;
    applied_at: string;
    days_waiting: number;
  }[];
  recent_hires: {
    application_id: string;
    job_id: string;
    job_title: string;
    candidate_name: string;
    hired_at: string | null;
  }[];
}

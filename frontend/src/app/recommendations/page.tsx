"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { useAuth } from "@/lib/auth-context";
import { getRecommendations, recordRecommendationEvent, submitFeedback } from "@/lib/api";
import { formatSalary } from "@/lib/format";
import JobDetailModal from "@/components/job-detail-modal";
import SkillGapChips from "@/components/skill-gap-chips";
import { ExternalFitBreakdown, SuitabilityBreakdown } from "@/components/match-breakdown";
import type {
  ExternalRanking,
  FeedbackReason,
  JobDetail,
  NativeSuitability,
  RecommendationItem,
} from "@/lib/types";
import {
  AlertCircle,
  ArrowRight,
  Building2,
  ChevronDown,
  ChevronRight,
  Compass,
  ExternalLink,
  GraduationCap,
  MapPin,
  RefreshCw,
  Route,
  Sparkles,
  Target,
  ThumbsDown,
  TrendingUp,
  UserCheck,
  Wrench,
  Zap,
} from "lucide-react";

/** Feedback is stored for evaluation; it does not change ranking weights. */
const FEEDBACK_REASONS: { value: FeedbackReason; label: string }[] = [
  { value: "relevant", label: "Relevant" },
  { value: "not_relevant", label: "Not relevant" },
  { value: "already_applied", label: "Already applied" },
  { value: "not_interested", label: "Not interested" },
  { value: "too_difficult", label: "Too difficult" },
  { value: "location_issue", label: "Location issue" },
  { value: "salary_issue", label: "Salary issue" },
  { value: "other", label: "Other" },
];

const FEED_TIMEOUT_MS = 60_000;

const isLive = (item: RecommendationItem) =>
  item.source_group === "adzuna" || item.job.source === "adzuna" || item.job.id.startsWith("adzuna-");

export default function RecommendationsPage() {
  const router = useRouter();
  const { user, token, isLoading: authLoading } = useAuth();
  const [selectedJob, setSelectedJob] = useState<JobDetail | null>(null);

  useEffect(() => {
    if (!authLoading && !user) router.push("/login");
  }, [authLoading, user, router]);

  const feedQuery = useQuery({
    queryKey: ["recommendations", token],
    enabled: Boolean(token),
    retry: false,
    staleTime: 5 * 60_000,
    queryFn: async ({ signal }) => {
      const data = await getRecommendations(token!, 30, AbortSignal.any([signal, AbortSignal.timeout(FEED_TIMEOUT_MS)]));
      data.items.forEach((it, idx) => {
        if (it.recommendation_id) {
          recordRecommendationEvent(
            { recommendation_id: it.recommendation_id, event_type: "impression", rank: idx + 1 },
            token!,
          ).catch(() => {});
        }
      });
      return data;
    },
  });
  const feed = feedQuery.data;

  if (authLoading || (feedQuery.isPending && Boolean(token))) {
    return (
      <div className="flex min-h-[70vh] flex-col items-center justify-center p-4">
        <div className="relative">
          <div className="h-16 w-16 animate-spin rounded-full border-4 border-teal-500/20 border-t-teal-400" />
          <Sparkles className="absolute inset-0 m-auto h-6 w-6 animate-pulse text-teal-400" />
        </div>
        <p className="mt-4 text-sm font-medium text-zinc-400">Finding your strong matches…</p>
      </div>
    );
  }

  const error = feedQuery.error;
  const timedOut = error instanceof DOMException && error.name === "TimeoutError";
  const items = feed?.items ?? [];
  const native = items.filter((it) => !isLive(it));
  const live = items.filter(isLive);

  return (
    <div className="min-h-screen bg-zinc-950 pb-20 text-zinc-100">
      <div className="relative overflow-hidden border-b border-zinc-800 bg-gradient-to-b from-teal-950/30 via-zinc-950 to-zinc-950 px-4 py-10 sm:px-6 lg:px-8">
        <div className="relative z-10 mx-auto flex max-w-6xl flex-col gap-6 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="mb-3 inline-flex items-center gap-2 rounded-full bg-teal-500/10 px-3 py-1 text-xs font-semibold text-teal-300 ring-1 ring-inset ring-teal-500/30">
              <Sparkles className="h-3.5 w-3.5" />
              Strong matches only
            </div>
            <h1 className="text-3xl font-black tracking-tight text-zinc-100 sm:text-4xl">AI Job Recommendations</h1>
            <p className="mt-2 max-w-2xl text-sm text-zinc-400 sm:text-base">
              Jobs posted here are ranked by how likely a recruiter is to shortlist you, from your verified and
              experience-based skill levels. Live jobs are ranked by fit on your skills, resume, education,
              experience and graduation year, and by how well they suit your location, salary, work-mode and job-type
              preferences.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={() => feedQuery.refetch()}
              disabled={feedQuery.isFetching}
              className="inline-flex items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-900/90 px-4 py-2.5 text-sm font-medium text-zinc-300 shadow-sm transition-all hover:bg-zinc-800 hover:text-zinc-100"
            >
              <RefreshCw className={`h-4 w-4 ${feedQuery.isFetching ? "animate-spin text-teal-400" : ""}`} />
              Refresh
            </button>
            <Link
              href="/profile"
              className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 shadow-lg shadow-teal-500/20 transition-all hover:bg-teal-400"
            >
              <UserCheck className="h-4 w-4" />
              Update Profile
            </Link>
          </div>
        </div>

        {feed && (
          <div className="relative z-10 mx-auto mt-8 max-w-6xl">
            <div className="flex flex-col items-start justify-between gap-4 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4 backdrop-blur-sm sm:flex-row sm:items-center sm:p-5">
              <div className="w-full flex-1 sm:w-auto">
                <div className="mb-2 flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    <TrendingUp className="h-3.5 w-3.5 text-teal-400" />
                    Profile Completeness: {feed.profile_completeness_score}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-800">
                  <div
                    className="h-full bg-gradient-to-r from-teal-500 to-cyan-400 transition-all duration-700"
                    style={{ width: `${feed.profile_completeness_score}%` }}
                  />
                </div>
                {feed.personalization_note && (
                  <p className="mt-2 flex items-start gap-1.5 text-xs text-zinc-400">
                    <Compass className="mt-px h-3.5 w-3.5 flex-shrink-0 text-teal-400" />
                    <span>{feed.personalization_note}</span>
                  </p>
                )}
              </div>
              {feed.profile_completeness_score < 80 && (
                <Link
                  href="/profile"
                  className="flex items-center gap-1 whitespace-nowrap pt-1 text-xs font-semibold text-teal-400 hover:text-teal-300 sm:pt-0"
                >
                  Improve profile <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="mx-auto max-w-6xl px-4 pt-8 sm:px-6 lg:px-8">
        {error && (
          <div className="mb-6 flex items-center gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-400">
            <AlertCircle className="h-5 w-5 flex-shrink-0" />
            <p>
              {timedOut
                ? "Recommendations took too long to load. Please refresh."
                : error instanceof Error
                  ? error.message
                  : "Failed to load recommendations"}
            </p>
          </div>
        )}

        {feed?.recommendation_type === "cold_start" ? (
          <EmptyState
            title="Add your skills to get recommendations"
            text="Upload a resume or add skills (with your experience in each) on your profile. Matches appear here once there is something to match on."
          />
        ) : feed && items.length === 0 ? (
          <EmptyState
            title="No strong matches right now"
            text="Only jobs that clear the strong-match standard are shown. Verifying your key skills, setting your experience per skill and filling in your career goals all sharpen the match."
          />
        ) : (
          feed && (
            <div className="space-y-10">
              {native.length > 0 && (
                <Section
                  title="Posted on this platform"
                  subtitle="Ranked by your chance of being shortlisted: the same score the employer sees."
                  icon={<Building2 className="h-4 w-4 text-teal-400" />}
                >
                  {native.map((item, i) => (
                    <RecCard key={item.job.id} item={item} rank={i + 1} token={token} onOpenLive={setSelectedJob} />
                  ))}
                </Section>
              )}
              {live.length > 0 && (
                <Section
                  title="Live from Adzuna"
                  subtitle="Ranked by fit on the agreed criteria and how well each job suits your preferences."
                  icon={<ExternalLink className="h-4 w-4 text-sky-400" />}
                >
                  {live.map((item, i) => (
                    <RecCard key={item.job.id} item={item} rank={i + 1} token={token} onOpenLive={setSelectedJob} />
                  ))}
                </Section>
              )}
            </div>
          )
        )}

        <JobDetailModal job={selectedJob} open={!!selectedJob} onClose={() => setSelectedJob(null)} />
      </div>
    </div>
  );
}

function Section({
  title,
  subtitle,
  icon,
  children,
}: {
  title: string;
  subtitle: string;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section>
      <div className="mb-4 border-b border-zinc-800/80 pb-3">
        <h2 className="flex items-center gap-2 text-lg font-bold text-zinc-100">
          {icon}
          {title}
        </h2>
        <p className="mt-0.5 text-xs text-zinc-500">{subtitle}</p>
      </div>
      <div className="space-y-4">{children}</div>
    </section>
  );
}

function EmptyState({ title, text }: { title: string; text: string }) {
  return (
    <div className="rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/30 p-12 text-center">
      <Compass className="mx-auto mb-3 h-12 w-12 text-zinc-600" />
      <h3 className="text-lg font-semibold text-zinc-200">{title}</h3>
      <p className="mx-auto mt-1 max-w-md text-sm text-zinc-400">{text}</p>
      <Link
        href="/profile"
        className="mt-4 inline-flex rounded-lg bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-200 hover:bg-zinc-700"
      >
        Go to profile
      </Link>
    </div>
  );
}

function RecCard({
  item,
  rank,
  token,
  onOpenLive,
}: {
  item: RecommendationItem;
  rank: number;
  token: string | null;
  onOpenLive: (job: JobDetail) => void;
}) {
  const live = isLive(item);
  const [open, setOpen] = useState(false);
  const [menu, setMenu] = useState(false);
  const [sending, setSending] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  const recordClick = () => {
    if (item.recommendation_id && token) {
      recordRecommendationEvent({ recommendation_id: item.recommendation_id, event_type: "clicked", rank }, token).catch(
        () => {},
      );
    }
  };
  const sendFeedback = async (reason: FeedbackReason) => {
    if (!token) return;
    setSending(true);
    try {
      const resp = await submitFeedback(
        { job_id: item.job.id, reason, recommendation_id: item.recommendation_id ?? undefined },
        token,
      );
      setNote(resp.personalization_note || "Thanks, your feedback is saved.");
    } catch (err) {
      setNote(err instanceof Error ? err.message : "Could not save feedback");
    } finally {
      setSending(false);
      setMenu(false);
    }
  };

  const headline = live
    ? (() => {
        const r = item.ranking as ExternalRanking | null | undefined;
        return r?.p_fit != null ? `${Math.round(100 * r.p_fit)}% fit` : `${Math.round(item.match_score)}% match`;
      })()
    : `${Math.round(item.match_score)}% shortlist chance`;

  return (
    <div className="group relative rounded-2xl border border-zinc-800/80 bg-zinc-900/50 p-6 shadow-md transition-all duration-200 hover:border-teal-500/30 hover:bg-zinc-900/80">
      <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-start">
        <div className="min-w-0 flex-1">
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <span
              className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-bold text-emerald-400"
              title="Clears the strong-match standard of the ranking model"
            >
              <Zap className="h-3.5 w-3.5 fill-current" />
              {headline}
            </span>
            <span className="rounded-full bg-zinc-800/80 px-2.5 py-0.5 text-xs font-medium text-zinc-400">#{rank}</span>
            {live && (
              <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-xs font-medium text-sky-300">
                <ExternalLink className="h-3 w-3" />
                Live · Adzuna
              </span>
            )}
            {item.job.is_remote && (
              <span className="rounded-full border border-teal-500/20 bg-teal-500/10 px-2.5 py-0.5 text-xs font-medium text-teal-400">
                Remote
              </span>
            )}
            {item.job.project_relevance && (
              <span
                className="inline-flex items-center gap-1 rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-0.5 text-xs font-semibold text-violet-300"
                title="Matches skills demonstrated in one of your projects"
              >
                <Wrench className="h-3 w-3" />
                {item.job.project_relevance}
              </span>
            )}
          </div>

          {live ? (
            <button
              type="button"
              onClick={() => onOpenLive(item.job)}
              className="inline-block text-left text-xl font-bold text-zinc-100 transition-colors group-hover:text-teal-400"
            >
              {item.job.title}
            </button>
          ) : (
            <Link
              href={`/jobs/${item.job.id}`}
              onClick={recordClick}
              className="inline-block text-xl font-bold text-zinc-100 transition-colors group-hover:text-teal-400"
            >
              {item.job.title}
            </Link>
          )}

          <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-400 sm:text-sm">
            <span className="font-semibold text-zinc-300">{item.job.company.name}</span>
            <span className="flex items-center gap-1">
              <MapPin className="h-3.5 w-3.5 text-zinc-500" />
              {item.job.location}
            </span>
            <span className="flex items-center gap-1">
              <GraduationCap className="h-3.5 w-3.5 text-zinc-500" />
              {item.job.experience_level.toUpperCase()}
            </span>
            {(item.job.salary_min || item.job.salary_max) && (
              <span className="font-medium text-zinc-300">
                {formatSalary(item.job.salary_min, item.job.salary_max, item.job.salary_currency, item.job.location)}
              </span>
            )}
          </div>

          {item.explanation?.summary && <p className="mt-3 text-xs text-zinc-400 sm:text-sm">{item.explanation.summary}</p>}

          {item.job.skill_gap && (
            <div className="mt-4">
              <SkillGapChips gap={item.job.skill_gap} />
            </div>
          )}

          {item.ranking && (
            <div className="mt-4 rounded-xl border border-zinc-800/80 bg-zinc-950/60">
              <button
                type="button"
                onClick={() => setOpen((v) => !v)}
                aria-expanded={open}
                className="flex w-full items-center justify-between px-3 py-2 text-left text-[11px] font-semibold uppercase tracking-wider text-zinc-400 hover:text-zinc-200"
              >
                Why this match
                <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? "rotate-180" : ""}`} />
              </button>
              {open && (
                <div className="border-t border-zinc-800/80 p-3">
                  {live ? (
                    <ExternalFitBreakdown r={item.ranking as ExternalRanking} />
                  ) : (
                    <SuitabilityBreakdown s={item.ranking as NativeSuitability} />
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="flex min-w-[180px] items-center justify-between gap-4 border-t border-zinc-800/80 pt-4 lg:flex-col lg:items-end lg:justify-center lg:border-l lg:border-t-0 lg:pl-6 lg:pt-0">
          <div className="space-y-1 text-left lg:text-right">
            <div className="text-xs text-zinc-400">
              Required skills held: <strong className="text-zinc-200">{Math.round(item.skill_match_score)}%</strong>
            </div>
            {item.content_similarity_score != null && (
              <div className="text-xs text-zinc-400">
                Resume–job fit: <strong className="text-zinc-200">{Math.round(item.content_similarity_score)}%</strong>
              </div>
            )}
          </div>

          {!live && (
            <div className="flex gap-2 lg:flex-col">
              <Link
                href={`/gap/${item.job.id}`}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs font-semibold text-zinc-300 transition-colors hover:border-teal-500/50 hover:text-teal-300"
              >
                <Target className="h-3.5 w-3.5" />
                Skill Gap
              </Link>
              <Link
                href={`/roadmap?jobId=${item.job.id}`}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs font-semibold text-zinc-300 transition-colors hover:border-teal-500/50 hover:text-teal-300"
              >
                <Route className="h-3.5 w-3.5" />
                Roadmap
              </Link>
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setMenu((v) => !v)}
                  disabled={sending}
                  aria-expanded={menu}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs font-semibold text-zinc-300 transition-colors hover:border-teal-500/50 hover:text-teal-300 disabled:opacity-50"
                >
                  <ThumbsDown className="h-3.5 w-3.5" />
                  {sending ? "Saving…" : menu ? "Close" : "Feedback"}
                </button>
                {menu && (
                  <div className="absolute bottom-full right-0 z-30 mb-1 w-48 rounded-xl border border-zinc-700 bg-zinc-900 p-1 shadow-2xl shadow-black/50">
                    <p className="px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      Tell us about this match
                    </p>
                    {FEEDBACK_REASONS.map((reason) => (
                      <button
                        key={reason.value}
                        type="button"
                        onClick={() => sendFeedback(reason.value)}
                        className="block w-full rounded-lg px-2.5 py-1.5 text-left text-xs text-zinc-300 transition-colors hover:bg-zinc-800 hover:text-zinc-100"
                      >
                        {reason.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {note && <p className="max-w-[200px] text-[11px] leading-snug text-teal-400 lg:text-right">{note}</p>}

          {live ? (
            <button
              type="button"
              onClick={() => onOpenLive(item.job)}
              className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 shadow-md shadow-teal-500/20 transition-all hover:bg-teal-400"
            >
              View Details
              <ChevronRight className="h-4 w-4" />
            </button>
          ) : (
            <Link
              href={`/jobs/${item.job.id}`}
              onClick={recordClick}
              className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 shadow-md shadow-teal-500/20 transition-all hover:bg-teal-400"
            >
              View & Apply
              <ChevronRight className="h-4 w-4" />
            </Link>
          )}
        </div>
      </div>
    </div>
  );
}

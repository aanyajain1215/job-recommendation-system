"use client";

import React, { useMemo, useRef, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { getJobs, searchJobsNL } from "@/lib/api";
import { JobDetail, JobListResponse, JobNlResponse, LiveStatus } from "@/lib/types";
import { formatSalary } from "@/lib/format";
import SkillGapChips from "@/components/skill-gap-chips";
import JobDetailModal from "@/components/job-detail-modal";
import {
  AlertTriangle,
  ArrowUpDown,
  Briefcase,
  Building2,
  Calendar,
  ChevronLeft,
  ChevronRight,
  Compass,
  ExternalLink,
  MapPin,
  Search,
  Sparkles,
  Wifi,
  X,
} from "lucide-react";

/** Transient live listing (fetched from Adzuna at query time, no DB row). */
const isLiveJob = (job: JobDetail) => job.source === "adzuna" || job.id.startsWith("adzuna-");

type Sort = "relevance" | "date" | "salary";

/** The committed search: lives in the URL, so it survives reloads, back/forward and sharing. */
interface Criteria {
  q: string;
  location: string;
  remote: boolean;
  type: string;
  level: string;
  skill: string;
  sort: Sort;
  page: number;
}

/** Longest a search may take before the page gives up and says so (the live leg has a 9 s server deadline). */
const REQUEST_TIMEOUT_MS = 25_000;

function readCriteria(sp: URLSearchParams): Criteria {
  const sort = sp.get("sort");
  const page = Number(sp.get("page") || "1");
  return {
    q: sp.get("q") ?? "",
    location: sp.get("location") ?? "",
    remote: sp.get("remote") === "1",
    type: sp.get("type") ?? "",
    level: sp.get("level") ?? "",
    skill: sp.get("skill") ?? "",
    sort: sort === "date" || sort === "salary" ? sort : "relevance",
    page: Number.isFinite(page) && page >= 1 ? Math.floor(page) : 1,
  };
}

function toQuery(c: Criteria): string {
  const p = new URLSearchParams();
  if (c.q.trim()) p.set("q", c.q.trim());
  if (c.location.trim()) p.set("location", c.location.trim());
  if (c.remote) p.set("remote", "1");
  if (c.type) p.set("type", c.type);
  if (c.level) p.set("level", c.level);
  if (c.skill.trim()) p.set("skill", c.skill.trim());
  if (c.sort !== "relevance") p.set("sort", c.sort);
  if (c.page > 1) p.set("page", String(c.page));
  return p.toString();
}

const hasCriteria = (c: Criteria) => Boolean(c.q || c.location || c.remote || c.type || c.level || c.skill);

/** Message for a live leg that did not return results normally (null = nothing to say). */
function liveNotice(status: LiveStatus | undefined, message: string | null | undefined): string | null {
  switch (status) {
    case "unavailable":
      return message || "Live jobs from Adzuna are unavailable right now. Showing jobs posted on this platform.";
    case "rejected":
      return message || "Adzuna could not run this search. Try a simpler keyword or location.";
    case "not_configured":
      return "Live job search is not configured on this server. Showing jobs posted on this platform.";
    default:
      return null;
  }
}

export default function JobsSearch() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const urlKey = searchParams.toString();
  const committed = useMemo(() => readCriteria(new URLSearchParams(urlKey)), [urlKey]);
  const active = hasCriteria(committed);

  // Text inputs are drafts until submitted; re-sync them when the URL changes
  // (back/forward, a chip click) by adjusting state during render.
  const [draftFor, setDraftFor] = useState(urlKey);
  const [q, setQ] = useState(committed.q);
  const [location, setLocation] = useState(committed.location);
  if (draftFor !== urlKey) {
    setDraftFor(urlKey);
    setQ(committed.q);
    setLocation(committed.location);
  }

  const commit = (patch: Partial<Criteria>) => {
    const next: Criteria = { ...committed, q, location, page: 1, ...patch };
    const query = toQuery(next);
    router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
  };

  // One request per committed search. React Query passes an AbortSignal that
  // fires when the search changes, so a slow stale request can neither keep
  // the spinner on nor overwrite newer results; the timeout guarantees the
  // loading state always ends.
  const results = useQuery<JobListResponse>({
    queryKey: ["jobs-search", urlKey],
    enabled: active,
    retry: false,
    staleTime: 60_000,
    placeholderData: keepPreviousData,
    queryFn: ({ signal }) =>
      getJobs(
        {
          q: committed.q || undefined,
          location: committed.location || undefined,
          is_remote: committed.remote ? true : undefined,
          employment_type: committed.type || undefined,
          experience_level: committed.level || undefined,
          skill: committed.skill || undefined,
          sort_by: committed.sort,
          page: committed.page,
        },
        AbortSignal.any([signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)]),
      ),
  });

  // Natural-language search: its result belongs to the search it was run from.
  const [nlQ, setNlQ] = useState("");
  const [nl, setNl] = useState<{ forKey: string; resp: JobNlResponse } | null>(null);
  const [nlLoading, setNlLoading] = useState(false);
  const [nlError, setNlError] = useState<string | null>(null);
  const nlAbort = useRef<AbortController | null>(null);
  const nlResult = nl && nl.forKey === urlKey ? nl.resp : null;
  const [selectedJob, setSelectedJob] = useState<JobDetail | null>(null);

  const handleNlSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const query = nlQ.trim();
    if (!query) return;
    nlAbort.current?.abort();
    const ctrl = new AbortController();
    nlAbort.current = ctrl;
    setNlLoading(true);
    setNlError(null);
    try {
      const resp = await searchJobsNL(query, AbortSignal.any([ctrl.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)]));
      if (!ctrl.signal.aborted) setNl({ forKey: urlKey, resp });
    } catch (err) {
      if (ctrl.signal.aborted) return; // superseded by a newer AI search
      const timedOut = err instanceof DOMException && err.name === "TimeoutError";
      setNlError(timedOut ? "AI search took too long. Please try again." : err instanceof Error ? err.message : "AI search failed");
    } finally {
      if (nlAbort.current === ctrl) setNlLoading(false);
    }
  };

  /** Clicking a parsed chip moves it into the standard filter form (and runs that search). */
  const applyNlFilter = (key: string, value: unknown) => {
    setNl(null);
    if (value === null || value === undefined) return;
    const v = String(value);
    switch (key) {
      case "keywords":
        return commit({ q: v });
      case "location":
        return commit({ location: v });
      case "remote_only":
        return commit({ remote: value === true || v === "true" });
      case "employment_type":
        return commit({ type: v });
      case "experience_level":
        return commit({ level: v });
      case "skills":
        return commit({ skill: v });
      default:
        return; // e.g. min_salary has no dedicated standard control yet
    }
  };

  const clearAll = () => {
    setNl(null);
    setQ("");
    setLocation("");
    router.replace(pathname, { scroll: false });
  };

  const data = results.data;
  const jobs: JobDetail[] = nlResult ? nlResult.items : active ? (data?.items ?? []) : [];
  const total = nlResult ? nlResult.total : active ? (data?.total ?? 0) : 0;
  const totalPages = nlResult ? 1 : (data?.total_pages ?? 1);
  const isLoading = !nlResult && active && results.isPending;
  const isRefreshing = !nlResult && active && results.isFetching && !results.isPending;
  const requestError = !nlResult && active && results.isError ? results.error : null;
  const timedOut = requestError instanceof DOMException && requestError.name === "TimeoutError";
  const notice = nlResult
    ? liveNotice(nlResult.live_status, nlResult.live_message)
    : active
      ? liveNotice(data?.live_status, data?.live_message)
      : null;

  return (
    <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="border-b border-zinc-800/80 pb-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-teal-400">
          <Compass className="h-4 w-4" />
          Job Board
        </div>
        <h1 className="mt-1 text-3xl font-bold tracking-tight text-zinc-100 sm:text-4xl">Search Open Positions</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Search open roles by title, skills, location, salary, or work type.
        </p>
      </div>

      {/* Natural-language AI search */}
      <div className="mt-6 rounded-2xl border border-teal-500/20 bg-gradient-to-br from-teal-950/40 via-zinc-900/40 to-zinc-900/40 p-5 shadow-xl">
        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold uppercase tracking-wider text-teal-400">
          <Sparkles className="h-3.5 w-3.5" />
          AI Search
        </div>
        <form onSubmit={handleNlSubmit} className="mt-3 flex flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={nlQ}
            onChange={(e) => setNlQ(e.target.value)}
            placeholder='Describe what you want: "remote python jobs under 100000"'
            className="flex-1 rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
            aria-label="Natural language job search"
          />
          <button
            type="submit"
            disabled={nlLoading || !nlQ.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-teal-500 px-5 py-2.5 text-sm font-semibold text-zinc-950 hover:bg-teal-400 disabled:opacity-50"
          >
            <Sparkles className={`h-4 w-4 ${nlLoading ? "animate-pulse" : ""}`} />
            {nlLoading ? "Searching…" : "AI Search"}
          </button>
        </form>
        {nlError && <p className="mt-2 text-xs text-rose-400">{nlError}</p>}
        <p className="mt-2 text-[11px] text-zinc-500">
          Describe what you are looking for in plain English (for example, &quot;remote Python roles under $100,000&quot;).
        </p>
      </div>

      {/* Filter & Search Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          setNl(null);
          commit({});
        }}
        className="mt-6 space-y-4 rounded-2xl border border-zinc-800/80 bg-zinc-900/40 p-5 shadow-xl backdrop-blur"
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="relative lg:col-span-2">
            <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-zinc-500">
              <Search className="h-4 w-4" />
            </div>
            <input
              type="text"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Job title, skill or keyword (e.g. 'data analyst', python)"
              aria-label="Keywords"
              className="block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2.5 pl-9 pr-8 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
            />
            {q && (
              <button
                type="button"
                onClick={() => setQ("")}
                aria-label="Clear keywords"
                className="absolute inset-y-0 right-0 flex items-center pr-2.5 text-zinc-500 hover:text-zinc-300"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          <div className="relative">
            <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-zinc-500">
              <MapPin className="h-4 w-4" />
            </div>
            <input
              type="text"
              value={location}
              onChange={(e) => setLocation(e.target.value)}
              placeholder="City or country (e.g. Pune, Berlin, UK)"
              aria-label="Location"
              className="block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2.5 pl-9 pr-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
            />
          </div>

          <div className="relative">
            <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-zinc-500">
              <ArrowUpDown className="h-4 w-4" />
            </div>
            <select
              value={committed.sort}
              onChange={(e) => commit({ sort: e.target.value as Sort })}
              aria-label="Sort"
              className="block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2.5 pl-9 pr-3 text-sm text-zinc-200 focus:border-teal-500 focus:outline-none"
            >
              <option value="relevance">Sort: Most Relevant</option>
              <option value="date">Sort: Newest First</option>
              <option value="salary">Sort: Highest Salary</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 border-t border-zinc-800/60 pt-2 sm:grid-cols-3">
          <select
            value={committed.type}
            onChange={(e) => commit({ type: e.target.value })}
            aria-label="Employment type"
            className="rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-300 focus:border-teal-500 focus:outline-none"
          >
            <option value="">All Employment Types</option>
            <option value="full_time">Full-Time</option>
            <option value="part_time">Part-Time</option>
            <option value="contract">Contract</option>
            <option value="internship">Internship</option>
          </select>

          <select
            value={committed.level}
            onChange={(e) => commit({ level: e.target.value })}
            aria-label="Seniority"
            className="rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-300 focus:border-teal-500 focus:outline-none"
          >
            <option value="">All Seniority Levels</option>
            <option value="entry">Fresher / Entry Level (0-1 yrs)</option>
            <option value="mid">Mid Level</option>
            <option value="senior">Senior</option>
            <option value="lead">Lead</option>
            <option value="executive">Executive</option>
          </select>

          <div className="flex items-center justify-between">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={committed.remote}
                onChange={(e) => commit({ remote: e.target.checked })}
                className="rounded border-zinc-700 bg-zinc-900 text-teal-500 focus:ring-teal-500"
              />
              <span className="flex items-center gap-1">
                <Wifi className="h-3.5 w-3.5 text-teal-400" />
                Remote Only
              </span>
            </label>

            <button
              type="submit"
              className="rounded-lg bg-teal-500 px-4 py-1.5 text-xs font-semibold text-zinc-950 shadow-sm shadow-teal-500/20 transition-all hover:bg-teal-400 active:scale-[0.98]"
            >
              Search
            </button>
          </div>
        </div>

        {active && (
          <div className="flex flex-wrap items-center gap-2 border-t border-zinc-800/40 pt-2 text-xs">
            <span className="font-medium text-zinc-500">Active Filters:</span>
            {committed.q && (
              <Chip tone="teal" label={`Query: "${committed.q}"`} onClear={() => commit({ q: "" })} />
            )}
            {committed.location && (
              <Chip label={`Location: ${committed.location}`} onClear={() => commit({ location: "" })} />
            )}
            {committed.remote && <Chip tone="teal" label="Remote Only" onClear={() => commit({ remote: false })} />}
            {committed.type && (
              <Chip label={committed.type.replace("_", "-")} onClear={() => commit({ type: "" })} capitalize />
            )}
            {committed.level && <Chip label={committed.level} onClear={() => commit({ level: "" })} capitalize />}
            {committed.skill && (
              <Chip tone="indigo" label={`Skill: ${committed.skill}`} onClear={() => commit({ skill: "" })} />
            )}
            <button
              type="button"
              onClick={clearAll}
              className="ml-auto text-xs text-rose-400 underline-offset-4 hover:text-rose-300 hover:underline"
            >
              Reset all
            </button>
          </div>
        )}
      </form>

      {/* NL mode banner + editable parsed-filter chips */}
      {nlResult && (
        <div className="mt-6 rounded-xl border border-teal-500/30 bg-teal-500/5 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs text-teal-300">
              <Sparkles className="h-3.5 w-3.5 text-teal-400" />
              <span>
                AI search &quot;{nlResult.q}&quot; → <strong>{nlResult.total}</strong> result(s)
              </span>
              <span className="rounded-full bg-zinc-800/80 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-300">
                {nlResult.mode === "llm" ? "AI Filters" : "Keyword Match"}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setNl(null)}
              className="text-xs text-teal-400 underline-offset-4 hover:text-teal-300 hover:underline"
            >
              Back to filter results
            </button>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
            <span className="text-zinc-500">Applied filters (click to move to the filter bar):</span>
            {Object.entries(nlResult.parsed_filters).flatMap(([key, value]) =>
              (Array.isArray(value) ? value : [value]).map((v) => (
                <button
                  key={`${key}:${String(v)}`}
                  type="button"
                  onClick={() => applyNlFilter(key, v)}
                  title="Move this parsed filter into the standard search form"
                  className="inline-flex items-center gap-1 rounded-full bg-zinc-800 px-2.5 py-0.5 text-zinc-300 transition-colors hover:bg-teal-500/20 hover:text-zinc-100"
                >
                  <span className="capitalize text-zinc-400">{key.replace(/_/g, " ")}:</span>
                  {v === true ? "yes" : v === false ? "no" : String(v)}
                  <X className="h-3 w-3" />
                </button>
              )),
            )}
          </div>
        </div>
      )}

      {notice && (
        <div
          role="status"
          className="mt-6 flex items-start gap-2 rounded-xl border border-amber-500/30 bg-amber-500/5 p-3 text-xs text-amber-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>{notice}</span>
        </div>
      )}

      {/* Results */}
      {!active && !nlResult ? (
        <div className="mt-8 rounded-2xl border border-zinc-800/80 bg-zinc-900/30 p-16 text-center">
          <Search className="mx-auto h-10 w-10 text-zinc-600" />
          <h3 className="mt-3 text-base font-semibold text-zinc-100">Search to see jobs</h3>
          <p className="mx-auto mt-1 max-w-sm text-xs text-zinc-400">
            Enter a job title, skill or location, or pick a filter. Results combine live listings from Adzuna with
            jobs posted on this platform.
          </p>
        </div>
      ) : (
        <>
          <div className="mt-6 flex items-center justify-between text-xs text-zinc-400">
            <span>
              {isLoading ? (
                "Searching…"
              ) : (
                <>
                  Found <strong className="text-zinc-100">{total}</strong> position(s)
                  {committed.q && !nlResult && <span> for &quot;{committed.q}&quot;</span>}
                  <span className="text-zinc-500"> · live from Adzuna + jobs posted on this platform</span>
                </>
              )}
              {isRefreshing && <span className="ml-2 text-zinc-500">Updating…</span>}
            </span>
            <span>
              Ordering:{" "}
              {committed.sort === "relevance" ? "Relevance" : committed.sort === "salary" ? "Highest salary" : "Newest"}
            </span>
          </div>

          {isLoading ? (
            <div className="mt-8 flex justify-center py-20" aria-busy="true">
              <div className="h-8 w-8 animate-spin rounded-full border-2 border-teal-500 border-t-transparent" />
            </div>
          ) : requestError ? (
            <div className="mt-8 rounded-2xl border border-rose-500/30 bg-rose-500/5 p-10 text-center">
              <AlertTriangle className="mx-auto h-8 w-8 text-rose-400" />
              <h3 className="mt-3 text-base font-semibold text-zinc-100">
                {timedOut ? "The search took too long" : "The search could not be completed"}
              </h3>
              <p className="mx-auto mt-1 max-w-sm text-xs text-zinc-400">
                {timedOut
                  ? "The job providers did not answer in time. Please try again."
                  : "Something went wrong while searching. Please try again."}
              </p>
              <button
                type="button"
                onClick={() => results.refetch()}
                className="mt-4 rounded-lg bg-zinc-800 px-4 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
              >
                Try again
              </button>
            </div>
          ) : jobs.length === 0 ? (
            <div className="mt-8 rounded-2xl border border-zinc-800/80 bg-zinc-900/30 p-16 text-center">
              <Briefcase className="mx-auto h-10 w-10 text-zinc-600" />
              <h3 className="mt-3 text-base font-semibold text-zinc-100">No matching jobs found</h3>
              <p className="mx-auto mt-1 max-w-sm text-xs text-zinc-400">
                Try broader keywords, another location, or fewer filters.
              </p>
              <button
                type="button"
                onClick={clearAll}
                className="mt-4 rounded-lg bg-zinc-800 px-4 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
              >
                Clear All Filters
              </button>
            </div>
          ) : (
            <div className={`mt-6 space-y-4 ${isRefreshing ? "opacity-60" : ""}`}>
              {jobs.map((job) => (
                <JobCard
                  key={job.id}
                  job={job}
                  onOpenLive={() => setSelectedJob(job)}
                  onSkill={(skill) => commit({ skill })}
                />
              ))}
            </div>
          )}

          {!nlResult && !isLoading && !requestError && totalPages > 1 && (
            <nav className="mt-6 flex items-center justify-center gap-3 text-xs text-zinc-400" aria-label="Pages">
              <button
                type="button"
                disabled={committed.page <= 1}
                onClick={() => commit({ q: committed.q, location: committed.location, page: committed.page - 1 })}
                className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Previous
              </button>
              <span>
                Page {committed.page} of {totalPages}
              </span>
              <button
                type="button"
                disabled={committed.page >= totalPages}
                onClick={() => commit({ q: committed.q, location: committed.location, page: committed.page + 1 })}
                className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </nav>
          )}
        </>
      )}

      <JobDetailModal job={selectedJob} open={!!selectedJob} onClose={() => setSelectedJob(null)} />
    </div>
  );
}

function Chip({
  label,
  onClear,
  tone,
  capitalize,
}: {
  label: string;
  onClear: () => void;
  tone?: "teal" | "indigo";
  capitalize?: boolean;
}) {
  const color =
    tone === "teal"
      ? "bg-teal-500/10 text-teal-300 ring-1 ring-teal-500/30"
      : tone === "indigo"
        ? "bg-indigo-500/10 text-indigo-300 ring-1 ring-indigo-500/30"
        : "bg-zinc-800 text-zinc-300";
  return (
    <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 ${color} ${capitalize ? "capitalize" : ""}`}>
      {label}
      <button type="button" onClick={onClear} aria-label={`Remove ${label}`} className="hover:text-zinc-100">
        <X className="h-3 w-3" />
      </button>
    </span>
  );
}

function JobCard({
  job,
  onOpenLive,
  onSkill,
}: {
  job: JobDetail;
  onOpenLive: () => void;
  onSkill: (skill: string) => void;
}) {
  // Live listings have no in-app detail route: show details in a popup, then apply on Adzuna.
  const live = isLiveJob(job);
  const body = (
    <>
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex items-center gap-1 text-xs font-semibold text-zinc-400">
              <Building2 className="h-3.5 w-3.5 text-zinc-500" />
              {job.company.name}
            </span>
            {live && (
              <span
                className="inline-flex items-center gap-1 rounded-full bg-sky-500/10 px-2 py-0.5 text-[11px] font-medium text-sky-300 ring-1 ring-sky-500/30"
                title="Fetched live from Adzuna — opens the original posting"
              >
                <ExternalLink className="h-2.5 w-2.5" />
                Live · Adzuna
              </span>
            )}
            {job.is_remote && (
              <span className="inline-flex items-center gap-1 rounded-full bg-teal-500/10 px-2 py-0.5 text-[11px] font-medium text-teal-300 ring-1 ring-teal-500/30">
                <Wifi className="h-2.5 w-2.5" />
                Remote
              </span>
            )}
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] font-medium capitalize text-zinc-300">
              {job.experience_level}
            </span>
          </div>

          <h2 className="mt-2 text-xl font-bold text-zinc-100 transition-colors group-hover:text-teal-300">{job.title}</h2>

          {job.snippet ? (
            <div
              className="mt-2 text-xs leading-relaxed text-zinc-300"
              dangerouslySetInnerHTML={{ __html: `...${job.snippet}...` }}
            />
          ) : (
            <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-zinc-400">{job.description}</p>
          )}
        </div>

        <div className="shrink-0 sm:text-right">
          {job.salary_min || job.salary_max ? (
            <div className="text-base font-bold text-zinc-100 sm:text-right">
              {formatSalary(job.salary_min, job.salary_max, job.salary_currency, job.location)}
            </div>
          ) : (
            <span className="text-xs text-zinc-500">Salary not stated</span>
          )}
          <div className="mt-1 flex items-center gap-1 text-xs text-zinc-500 sm:justify-end">
            <MapPin className="h-3 w-3" />
            <span>{job.location}</span>
          </div>
        </div>
      </div>

      {job.skill_gap && (
        <div className="mt-4 border-t border-zinc-800/60 pt-3">
          <SkillGapChips gap={job.skill_gap} compact />
        </div>
      )}

      {job.skills && job.skills.length > 0 && (
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-zinc-800/60 pt-4">
          <span className="text-[11px] uppercase tracking-wider text-zinc-500">Skills:</span>
          {job.skills.map((sk) => (
            <button
              key={sk.skill_name}
              type="button"
              onClick={(e) => {
                e.preventDefault();
                e.stopPropagation();
                onSkill(sk.skill_name);
              }}
              title={`Search jobs needing ${sk.skill_name}`}
              className="inline-flex items-center gap-1 rounded bg-zinc-800/80 px-2 py-0.5 text-xs text-zinc-300 transition-colors hover:bg-teal-500/20 hover:text-zinc-100"
            >
              <Sparkles className="h-2.5 w-2.5 text-teal-400" />
              {sk.skill_name}
            </button>
          ))}
          <div className="ml-auto flex items-center gap-1 text-[11px] text-zinc-500">
            <Calendar className="h-3 w-3" />
            <span>{new Date(job.created_at).toLocaleDateString()}</span>
          </div>
        </div>
      )}
    </>
  );
  const cls =
    "group block w-full rounded-2xl border border-zinc-800/80 bg-zinc-900/40 p-6 text-left shadow-md backdrop-blur transition-all hover:border-zinc-700 hover:bg-zinc-900/70";
  if (!live) {
    return (
      <Link href={`/jobs/${job.id}`} className={cls}>
        {body}
      </Link>
    );
  }
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={onOpenLive}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onOpenLive();
        }
      }}
      title="View job details"
      className={`${cls} cursor-pointer`}
    >
      {body}
    </div>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";
import { MapPin } from "lucide-react";

type Tier = "Top match" | "Strong match" | "Possible";

/** Illustrative sample matches. Not real postings. */
const SAMPLES: {
  company: string;
  role: string;
  location: string;
  salary: string;
  tier: Tier;
  filled: number;
  likelihood: string;
  have: string[];
  learning: string[];
  missing: string[];
  why: string;
}[] = [
  {
    company: "Lumen Analytics",
    role: "Machine Learning Engineer",
    location: "Bengaluru · Hybrid",
    salary: "₹18L – 26L",
    tier: "Top match",
    filled: 16,
    likelihood: "2.4× average",
    have: ["Python", "PyTorch", "SQL", "Docker"],
    learning: ["Kubernetes"],
    missing: ["Apache Spark"],
    why: "strong resume–description fit, 4 of 6 required skills, and you're already learning Kubernetes.",
  },
  {
    company: "Brightline Retail",
    role: "Data Analyst",
    location: "Mumbai · On-site",
    salary: "₹9L – 14L",
    tier: "Strong match",
    filled: 12,
    likelihood: "1.6× average",
    have: ["SQL", "Python", "Excel"],
    learning: ["Power BI"],
    missing: ["Tableau"],
    why: "your SQL and Python cover the core of the role; Tableau is the one clear gap.",
  },
  {
    company: "Cloudnest",
    role: "Backend Engineer",
    location: "Hyderabad · Remote",
    salary: "₹14L – 20L",
    tier: "Possible",
    filled: 7,
    likelihood: "0.9× average",
    have: ["Node.js", "PostgreSQL"],
    learning: ["Docker"],
    missing: ["Go", "Kubernetes"],
    why: "the domain fits, but it asks for Go and Kubernetes, which aren't on your resume yet.",
  },
];

const TIER_STYLE: Record<Tier, { chip: string; dot: string }> = {
  "Top match": { chip: "bg-emerald-500/10 text-emerald-300", dot: "bg-emerald-500" },
  "Strong match": { chip: "bg-cyan-500/10 text-cyan-300", dot: "bg-cyan-500" },
  Possible: { chip: "bg-zinc-800 text-zinc-400", dot: "bg-zinc-600" },
};

/**
 * The hero's sample feed. Steps through three ranked matches so a visitor sees
 * what the product does (tiers, likelihood, skill gaps) without signing up.
 * Timing is driven by the CSS progress bar, so hover, focus and off-screen all
 * pause it for free; with reduced motion it never auto-advances.
 */
export function MatchFeed() {
  const [active, setActive] = useState(0);
  const [prev, setPrev] = useState<number | null>(null);
  const [onScreen, setOnScreen] = useState(true);
  const [focused, setFocused] = useState(false);
  // Slides start idle and switch on a frame after mount, so the first card
  // assembles (bars fill, chips arrive) instead of appearing fully formed.
  const [ready, setReady] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const id = requestAnimationFrame(() => setReady(true));
    return () => cancelAnimationFrame(id);
  }, []);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setOnScreen(e.isIntersecting));
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const go = (i: number) => {
    if (i === active) return;
    setPrev(active);
    setActive(i);
  };

  const job = SAMPLES[active];

  return (
    <div
      ref={ref}
      className="feed relative mx-auto w-full max-w-[30rem]"
      data-paused={!onScreen || focused ? "" : undefined}
      onFocus={() => setFocused(true)}
      onBlur={() => setFocused(false)}
    >
      {/* Stacked cards behind, for depth */}
      <div className="absolute inset-x-10 -bottom-5 h-full rounded-2xl border border-zinc-800 bg-zinc-900/40" />
      <div className="absolute inset-x-5 -bottom-2.5 h-full rounded-2xl border border-zinc-800 bg-zinc-900/60" />

      <div className="relative rounded-2xl border border-zinc-800 bg-zinc-900 shadow-xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3">
          <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
            Example feed · #<span key={active} className="num-in tabular">{active + 1}</span> of 48
          </span>
          <span
            key={job.tier}
            className={`num-in inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${TIER_STYLE[job.tier].chip}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${TIER_STYLE[job.tier].dot}`} />
            {job.tier}
          </span>
        </div>

        <div className="grid">
          {SAMPLES.map((s, i) => (
            <Slide
              key={s.role}
              job={s}
              state={!ready ? "idle" : i === active ? "active" : i === prev ? "leaving" : "idle"}
            />
          ))}
        </div>

        {/* Pager: progress drives the auto-advance */}
        <div className="flex items-center gap-2 border-t border-zinc-800 px-5 py-3">
          {SAMPLES.map((s, i) => (
            <button
              key={s.role}
              type="button"
              onClick={() => go(i)}
              aria-label={`Show sample match ${i + 1}: ${s.role}`}
              aria-current={i === active ? "true" : undefined}
              className="group relative -my-2 py-2"
            >
              <span className="block h-[3px] w-8 overflow-hidden rounded-full bg-zinc-800 transition-colors group-hover:bg-zinc-700">
                {ready && i === active && (
                  <span
                    key={active}
                    className="feed-progress block h-full w-full rounded-full bg-zinc-100"
                    onAnimationEnd={() => go((active + 1) % SAMPLES.length)}
                  />
                )}
              </span>
            </button>
          ))}
          <span className="ml-auto text-xs text-zinc-500">Sample data</span>
        </div>
      </div>
    </div>
  );
}

function Slide({ job, state }: { job: (typeof SAMPLES)[number]; state: "active" | "leaving" | "idle" }) {
  let chip = 0;
  const chipDelay = () => ({ transitionDelay: `${460 + chip++ * 45}ms` });

  return (
    <div className="feed-slide px-5 pb-5 pt-4" data-state={state} aria-hidden={state !== "active"}>
      <p className="text-sm text-zinc-500">{job.company}</p>
      <h3 className="mt-0.5 text-xl font-semibold text-zinc-100">{job.role}</h3>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-zinc-400">
        <span className="inline-flex items-center gap-1">
          <MapPin className="h-3.5 w-3.5" /> {job.location}
        </span>
        <span className="tabular font-mono text-zinc-300">{job.salary}</span>
      </div>

      {/* Calibrated likelihood */}
      <div className="mt-5 rounded-xl border border-zinc-800 bg-zinc-950/50 p-4">
        <div className="flex items-baseline justify-between text-sm">
          <span className="text-zinc-400">Likelihood you&apos;d apply</span>
          <span className="tabular font-mono font-medium text-zinc-100">{job.likelihood}</span>
        </div>
        <div className="mt-3 flex gap-1">
          {Array.from({ length: 20 }).map((_, i) => (
            <span key={i} className="h-1.5 flex-1 overflow-hidden rounded-full bg-zinc-800">
              {i < job.filled && (
                <span
                  className="feed-bar block h-full w-full rounded-full bg-zinc-100"
                  style={{ transitionDelay: `${200 + i * 18}ms` }}
                />
              )}
            </span>
          ))}
        </div>
      </div>

      {/* Skill gap */}
      <div className="mt-5 space-y-2.5 text-sm">
        <Row label="You have">
          {job.have.map((s) => (
            <Chip key={s} className="bg-emerald-500/10 text-emerald-300" style={chipDelay()}>
              {s}
            </Chip>
          ))}
        </Row>
        <Row label="Learning">
          {job.learning.map((s) => (
            <Chip key={s} className="bg-amber-500/15 text-amber-300" style={chipDelay()}>
              {s}
            </Chip>
          ))}
        </Row>
        <Row label="Missing">
          {job.missing.map((s) => (
            <Chip key={s} className="bg-rose-500/10 text-rose-300" style={chipDelay()}>
              {s}
            </Chip>
          ))}
        </Row>
      </div>

      <p className="mt-5 border-t border-zinc-800 pt-4 text-sm leading-relaxed text-zinc-400">
        <span className="font-medium text-zinc-100">Why it&apos;s ranked here: </span>
        {job.why}
      </p>
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-start gap-3">
      <span className="w-20 shrink-0 pt-0.5 text-zinc-500">{label}</span>
      <div className="flex flex-wrap gap-1.5">{children}</div>
    </div>
  );
}

function Chip({
  className,
  style,
  children,
}: {
  className: string;
  style: React.CSSProperties;
  children: React.ReactNode;
}) {
  return (
    <span className={`feed-chip rounded-md px-2 py-0.5 text-[13px] font-medium ${className}`} style={style}>
      {children}
    </span>
  );
}

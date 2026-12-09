import Link from "next/link";
import { Wordmark } from "@/components/brand-mark";

/** Split layout shared by sign-in and sign-up. */
export function AuthShell({
  title,
  subtitle,
  children,
  footer,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
  footer: React.ReactNode;
}) {
  return (
    <div className="grid min-h-[calc(100dvh-4rem)] grid-cols-1 lg:grid-cols-2">
      <div className="flex items-center justify-center px-4 py-12 sm:px-6">
        <div className="rise w-full max-w-[26rem]">
          <h1 className="font-display text-5xl text-zinc-100">{title}</h1>
          <p className="mt-3 text-[15px] text-zinc-400">{subtitle}</p>
          <div className="mt-9">{children}</div>
          <div className="mt-8 text-sm text-zinc-500">{footer}</div>
        </div>
      </div>

      <aside className="relative hidden overflow-hidden bg-[#141413] lg:flex lg:flex-col lg:p-12">
        <div
          className="pointer-events-none absolute inset-0 opacity-[0.07]"
          style={{
            backgroundImage: "radial-gradient(#f6f5f1 1px, transparent 1px)",
            backgroundSize: "22px 22px",
          }}
        />
        <Link href="/" className="relative w-fit [&_span]:!text-[#f6f5f1]">
          <Wordmark />
        </Link>

        <p className="rise relative mt-14 max-w-md font-display text-[2.5rem] leading-[1.1] text-[#f6f5f1]">
          Find roles that fit your skills, and see <span className="text-[#d8f45a]">exactly</span> what you&apos;d
          need for the rest.
        </p>

        <div className="relative mt-12 flex flex-1 flex-col justify-center gap-4">
          {SAMPLE_MATCHES.map((job, i) => (
            <div
              key={job.role}
              className={`rise w-full max-w-[25rem] ${job.offset}`}
              style={{ animationDelay: `${200 + i * 140}ms` }}
            >
              <SampleMatchCard job={job} floatDelay={`${i * -2.2}s`} />
            </div>
          ))}
        </div>
      </aside>
    </div>
  );
}

type Tier = "Top match" | "Strong match" | "Possible";

const SAMPLE_MATCHES: {
  role: string;
  company: string;
  location: string;
  tier: Tier;
  have: string[];
  missing: string[];
  offset: string;
}[] = [
  {
    role: "Frontend Developer",
    company: "Pixelcraft Studio",
    location: "Pune · Remote",
    tier: "Top match",
    have: ["React", "TypeScript", "Tailwind"],
    missing: [],
    offset: "",
  },
  {
    role: "Data Analyst",
    company: "Brightline Retail",
    location: "Bengaluru",
    tier: "Strong match",
    have: ["SQL", "Python"],
    missing: ["Tableau"],
    offset: "ml-10",
  },
  {
    role: "Backend Engineer",
    company: "Cloudnest",
    location: "Hyderabad · Hybrid",
    tier: "Possible",
    have: ["Node.js"],
    missing: ["Go", "Kubernetes"],
    offset: "ml-4",
  },
];

const TIER_STYLE: Record<Tier, string> = {
  "Top match": "bg-[#d8f45a] text-[#141413]",
  "Strong match": "bg-white/10 text-[#f6f5f1]",
  Possible: "border border-white/15 text-[#9c978b]",
};

function SampleMatchCard({ job, floatDelay }: { job: (typeof SAMPLE_MATCHES)[number]; floatDelay: string }) {
  return (
    <div
      className="float rounded-2xl border border-white/10 bg-white/[0.04] p-5 shadow-2xl shadow-black/40"
      style={{ animationDelay: floatDelay }}
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="truncate text-xs text-[#9c978b]">
            {job.company} · {job.location}
          </p>
          <p className="mt-1 text-[15px] font-medium text-[#f6f5f1]">{job.role}</p>
        </div>
        <span className={`shrink-0 rounded-full px-2.5 py-1 text-[11px] font-medium ${TIER_STYLE[job.tier]}`}>
          {job.tier}
        </span>
      </div>
      <div className="mt-4 flex flex-wrap gap-1.5">
        {job.have.map((s) => (
          <span key={s} className="rounded-md bg-[#d8f45a]/10 px-2 py-0.5 text-xs font-medium text-[#d8f45a]">
            {s}
          </span>
        ))}
        {job.missing.map((s) => (
          <span key={s} className="rounded-md border border-dashed border-white/20 px-2 py-0.5 text-xs text-[#9c978b]">
            + {s}
          </span>
        ))}
      </div>
    </div>
  );
}

export const authInputClass =
  "block h-11 w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3.5 text-[15px] text-zinc-100 placeholder-zinc-600 transition-colors focus:border-zinc-500 focus:outline-none";

export const authLabelClass = "mb-1.5 block text-sm font-medium text-zinc-300";

export const authButtonClass =
  "group flex h-11 w-full items-center justify-center gap-2 rounded-full bg-zinc-100 px-4 text-[15px] font-medium text-zinc-950 transition-colors hover:bg-zinc-300 disabled:opacity-50";

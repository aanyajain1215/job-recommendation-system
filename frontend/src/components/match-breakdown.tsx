/**
 * Breakdowns of the two learned rankings, shared by the seeker's feed, the
 * job's gap view and the employer's talent list, so every surface shows the
 * same numbers the same way.
 */
import type { ExternalRanking, NativeSuitability, ProficiencyLevel, SuitabilitySkill } from "@/lib/types";
import { AlertCircle, BadgeCheck, CircleDashed, XCircle } from "lucide-react";

const cap = (s: string | null | undefined) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");

/** 18 -> "1 yr 6 mo"; null -> null (caller says "Experience not set"). */
export function formatExperience(months: number | null | undefined): string | null {
  if (months == null) return null;
  const y = Math.floor(months / 12);
  const m = months % 12;
  if (y && m) return `${y} yr ${m} mo`;
  if (y) return `${y} yr`;
  return `${m} mo`;
}

const CATEGORY_TEXT: Record<string, string> = {
  verified_above: "Verified above the level needed",
  verified_at: "Verified at the level needed",
  verified_below: "Verified below the level needed",
  exp_at: "Experience suggests the level needed",
  exp_below: "Experience suggests a lower level",
  not_set: "Listed, experience not set",
  missing: "Not on the profile",
  verified_at_or_above: "Verified at or above the level needed",
  unverified: "Listed, not verified",
};

function SkillRow({ row, tone }: { row: SuitabilitySkill; tone: "verified" | "unverified" | "missing" }) {
  const exp = formatExperience(row.experience_months);
  const Icon = tone === "verified" ? BadgeCheck : tone === "unverified" ? CircleDashed : XCircle;
  const color = tone === "verified" ? "text-emerald-400" : tone === "unverified" ? "text-amber-300" : "text-rose-400";
  return (
    <li className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 py-1 text-xs">
      <span className="flex items-center gap-1.5 text-zinc-200">
        <Icon className={`h-3.5 w-3.5 ${color}`} />
        <span className="font-medium">{row.skill}</span>
        {!row.required && <span className="text-[10px] text-zinc-500">(nice to have)</span>}
      </span>
      <span className="text-zinc-400">
        needs <span className="text-zinc-300">{cap(row.required_level)}</span>
        {tone === "verified" && (
          <>
            {" · "}verified <span className="text-emerald-300">{cap(row.verified_level)}</span>
            {row.verified_score != null && <span className="text-zinc-500"> ({Math.round(row.verified_score)}/100)</span>}
          </>
        )}
        {tone === "unverified" && (
          <>
            {" · "}
            {exp ? (
              <>
                {exp} experience → <span className="text-amber-200">{cap(row.experience_level)}</span>
              </>
            ) : (
              <span className="text-zinc-500">Experience not set</span>
            )}
          </>
        )}
      </span>
      <span className="w-full text-[11px] text-zinc-500">{CATEGORY_TEXT[row.category] ?? row.category}</span>
    </li>
  );
}

export function SuitabilityBreakdown({ s, compact = false }: { s: NativeSuitability; compact?: boolean }) {
  const groups: [string, SuitabilitySkill[], "verified" | "unverified" | "missing"][] = [
    ["Verified skills", s.verified_skills, "verified"],
    ["Not yet verified", s.unverified_skills, "unverified"],
    ["Missing", s.missing_skills, "missing"],
  ];
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-sm font-semibold text-zinc-100">
          {Math.round(s.score)}% chance of being shortlisted
        </span>
        <span className="text-[11px] text-zinc-500">
          Role type: {s.context === "mid" ? "experienced" : s.context}
        </span>
      </div>
      {s.reference_score != null && (
        <p className={`text-[11px] ${s.strong ? "text-emerald-400" : "text-zinc-400"}`}>
          {s.strong
            ? `Strong match: at or above the ${Math.round(s.reference_score)}% bar for this job.`
            : `Bar for a strong match: ${Math.round(s.reference_score)}% (every required skill verified at the required level).`}
        </p>
      )}
      {groups.map(([title, rows, tone]) =>
        rows.length ? (
          <div key={title}>
            <p className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">{title}</p>
            <ul className="divide-y divide-zinc-800/60">
              {(compact ? rows.slice(0, 4) : rows).map((r) => (
                <SkillRow key={`${title}-${r.skill}`} row={r} tone={tone} />
              ))}
            </ul>
          </div>
        ) : null,
      )}
      {!compact && <ProvenanceNote provenance={s.provenance} />}
    </div>
  );
}

export const CRITERION_LABEL: Record<string, string> = {
  skills: "Skills",
  resume_text_fit: "Resume–job text fit",
  education: "Education",
  experience: "Experience",
  graduation_year: "Graduation year",
  career_stage_fit: "Career stage vs role level",
  eligibility_gate: "Eligibility (years / degree / stage)",
  interaction: "Combined effects",
};

const PREFERENCE_LABEL = (term: string) => {
  const [k, v] = term.split("|")[0].split("=");
  const base: Record<string, string> = {
    location: "Location",
    work_mode: "Work mode",
    salary_log: "Salary vs your expectation",
    employment_type: "Job type",
  };
  return v ? `${base[k] ?? k}: ${v.replace(/_/g, " ")}` : (base[k] ?? k);
};

/** Signed bar: logit points, scaled to the largest magnitude shown. */
function Bars({ items }: { items: [string, number][] }) {
  const max = Math.max(0.01, ...items.map(([, v]) => Math.abs(v)));
  return (
    <ul className="space-y-1">
      {items.map(([label, v]) => (
        <li key={label} className="grid grid-cols-[minmax(0,11rem)_1fr_3rem] items-center gap-2 text-[11px]">
          <span className="truncate text-zinc-400" title={label}>
            {label}
          </span>
          <span className="relative h-1.5 rounded bg-zinc-800">
            <span
              className={`absolute top-0 h-1.5 rounded ${v >= 0 ? "left-1/2 bg-teal-400" : "right-1/2 bg-rose-400"}`}
              style={{ width: `${(50 * Math.abs(v)) / max}%` }}
            />
          </span>
          <span className={`text-right font-mono ${v >= 0 ? "text-teal-300" : "text-rose-300"}`}>
            {v >= 0 ? "+" : ""}
            {v.toFixed(2)}
          </span>
        </li>
      ))}
    </ul>
  );
}

export function ExternalFitBreakdown({ r }: { r: ExternalRanking }) {
  const fit = Object.entries(r.fit_by_criterion)
    .map(([k, v]) => [CRITERION_LABEL[k] ?? k, v] as [string, number])
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const pref = Object.entries(r.preference_terms).map(([k, v]) => [PREFERENCE_LABEL(k), v] as [string, number]);
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-zinc-400">
        {r.p_fit != null && (
          <span>
            Fit: <strong className="text-zinc-100">{Math.round(100 * r.p_fit)}%</strong>
          </span>
        )}
        {r.p_apply != null && (
          <span>
            Suits your preferences: <strong className="text-zinc-100">{Math.round(100 * r.p_apply)}%</strong>
          </span>
        )}
      </div>
      {fit.length > 0 && (
        <div>
          <p className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            What drives the fit (learned effect)
          </p>
          <Bars items={fit} />
        </div>
      )}
      {pref.length > 0 && (
        <div>
          <p className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">Your preferences</p>
          <Bars items={pref} />
        </div>
      )}
      {r.notes.map((n) => (
        <p key={n} className="flex items-center gap-1.5 text-[11px] text-zinc-500">
          <AlertCircle className="h-3 w-3" /> {n}
        </p>
      ))}
    </div>
  );
}

export function ProvenanceNote({ provenance }: { provenance: string | null | undefined }) {
  if (!provenance || !provenance.toLowerCase().includes("synthetic")) return null;
  return (
    <p className="text-[11px] text-zinc-500">
      Shortlist and preference estimates come from a conjoint model fitted on synthetic survey responses until the
      real survey is collected.
    </p>
  );
}

export const LEVEL_ORDER: ProficiencyLevel[] = ["beginner", "intermediate", "advanced", "expert"];

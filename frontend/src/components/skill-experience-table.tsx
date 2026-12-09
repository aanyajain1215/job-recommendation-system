"use client";

/**
 * Profile skills: experience in years + months per skill. Two separate
 * columns, never merged:
 *   From experience: the level the experience implies (learned month bands
 *                    from the backend); "Experience not set" when empty.
 *   Verified:        the latest MCQ-verified level and its 0-100 score.
 * There is no hand-picked level: the level follows from experience, and
 * only a test can verify it.
 */
import Link from "next/link";
import { BadgeCheck, RotateCcw, ShieldQuestion, Trash2 } from "lucide-react";
import type { LevelBands, ProficiencyLevel, ProfileSkillItem } from "@/lib/types";
import { formatExperience } from "@/components/match-breakdown";

const cap = (s: string | null | undefined) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");

/** Level for a number of months under the learned bands (null = not set / no bands). */
export function levelFromMonths(months: number | null | undefined, bands: LevelBands | null | undefined) {
  if (months == null || !bands) return null;
  for (const [level, b] of Object.entries(bands)) {
    if (months >= b.from_months && (b.to_months == null || months <= b.to_months)) return level as ProficiencyLevel;
  }
  const last = Object.entries(bands).at(-1);
  return last && months > (last[1].to_months ?? Infinity) ? (last[0] as ProficiencyLevel) : null;
}

/** Months held by a row (months field, else the older years field). */
export function monthsOf(s: ProfileSkillItem): number | null {
  if (s.experience_months != null) return s.experience_months;
  if (s.years_of_experience != null) return Math.round(s.years_of_experience * 12);
  return null;
}

const YEARS = Array.from({ length: 31 }, (_, i) => i);
const MONTHS = Array.from({ length: 12 }, (_, i) => i);

export function SkillExperienceTable({
  skills,
  bands,
  onChange,
  onRemove,
}: {
  skills: ProfileSkillItem[];
  bands: LevelBands | null | undefined;
  onChange: (index: number, months: number | null) => void;
  onRemove: (index: number) => void;
}) {
  if (skills.length === 0) {
    return <p className="text-xs text-zinc-500">No skills yet: search above, or upload a resume to fill them in.</p>;
  }
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-xs">
        <thead>
          <tr className="border-b border-zinc-800 text-[10px] uppercase tracking-wider text-zinc-500">
            <th className="py-2 pr-3 font-semibold">Skill</th>
            <th className="py-2 pr-3 font-semibold">Experience</th>
            <th className="py-2 pr-3 font-semibold" title="Level your experience implies (learned from job postings)">
              From experience
            </th>
            <th className="py-2 pr-3 font-semibold" title="Latest MCQ test result">
              Verified
            </th>
            <th className="py-2 font-semibold">
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-zinc-800/60">
          {skills.map((s, i) => {
            const months = monthsOf(s);
            const notSet = months == null;
            const years = notSet ? 0 : Math.floor(months / 12);
            const rem = notSet ? 0 : months % 12;
            const fromExp = levelFromMonths(months, bands) ?? (notSet ? null : s.experience_level ?? null);
            const verified = s.assessed_proficiency_level;
            return (
              <tr key={`${s.skill_name}-${i}`} className="align-middle">
                <td className="py-2.5 pr-3">
                  <span className="font-semibold text-zinc-100">{s.skill_name}</span>
                  {s.category && <span className="ml-1.5 text-[10px] uppercase text-zinc-500">{s.category}</span>}
                </td>
                <td className="py-2.5 pr-3">
                  <div className="flex items-center gap-1.5">
                    <select
                      aria-label={`Years of ${s.skill_name} experience`}
                      value={notSet ? "" : years}
                      onChange={(e) => {
                        const v = e.target.value;
                        onChange(i, v === "" ? null : Number(v) * 12 + rem);
                      }}
                      className="rounded-md border border-zinc-700 bg-zinc-900 px-1.5 py-1 text-zinc-200 focus:border-teal-500 focus:outline-none"
                    >
                      <option value="">Not set</option>
                      {YEARS.map((y) => (
                        <option key={y} value={y}>
                          {y} yr
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label={`Months of ${s.skill_name} experience`}
                      value={notSet ? "" : rem}
                      disabled={notSet}
                      onChange={(e) => onChange(i, years * 12 + Number(e.target.value))}
                      className="rounded-md border border-zinc-700 bg-zinc-900 px-1.5 py-1 text-zinc-200 focus:border-teal-500 focus:outline-none disabled:opacity-40"
                    >
                      {notSet && <option value="">–</option>}
                      {MONTHS.map((m) => (
                        <option key={m} value={m}>
                          {m} mo
                        </option>
                      ))}
                    </select>
                  </div>
                </td>
                <td className="py-2.5 pr-3">
                  {fromExp ? (
                    <span
                      className="rounded-full bg-zinc-800 px-2 py-0.5 font-medium text-zinc-200"
                      title={`${formatExperience(months)} of experience`}
                    >
                      {cap(fromExp)}
                    </span>
                  ) : (
                    <span className="text-zinc-500">Experience not set</span>
                  )}
                </td>
                <td className="py-2.5 pr-3">
                  {verified ? (
                    <span
                      className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 font-medium text-emerald-300 ring-1 ring-inset ring-emerald-500/30"
                      title={
                        s.assessment_weaknesses?.length
                          ? `Work on: ${s.assessment_weaknesses.join(", ")}`
                          : "Latest MCQ test result"
                      }
                    >
                      <BadgeCheck className="h-3 w-3" />
                      {cap(verified)}
                      {s.verified_score != null && (
                        <span className="text-emerald-400/80">· {Math.round(s.verified_score)}/100</span>
                      )}
                    </span>
                  ) : (
                    <span className="text-zinc-500">Not verified</span>
                  )}
                </td>
                <td className="py-2.5">
                  <div className="flex items-center justify-end gap-2">
                    <Link
                      href={`/copilot?assess=${encodeURIComponent(s.skill_name)}`}
                      className="inline-flex items-center gap-1 rounded-md border border-teal-500/30 bg-teal-500/5 px-2 py-1 text-[11px] font-medium text-teal-300 hover:bg-teal-500/15"
                      title={
                        verified
                          ? "Take a new test: the latest result is used and the history is kept"
                          : "Take a short MCQ test to verify your level"
                      }
                    >
                      {verified ? <RotateCcw className="h-3 w-3" /> : <ShieldQuestion className="h-3 w-3" />}
                      {verified ? "Reverify" : "Verify"}
                    </Link>
                    <button
                      type="button"
                      onClick={() => onRemove(i)}
                      aria-label={`Remove ${s.skill_name}`}
                      className="text-zinc-500 hover:text-rose-400"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

"use client";

/**
 * Eligibility (graduation year, highest education) and job preferences
 * (locations, salary range, job types, work arrangements). Eligibility is
 * auto-filled from the resume and can be corrected; a manual value is kept
 * when the resume is parsed again.
 */
import { useState } from "react";
import { GraduationCap, MapPin, Plus, Target, X } from "lucide-react";
import type { EducationLevel, JobTypePref, WorkModePref } from "@/lib/types";

export interface EligibilityPrefs {
  graduationYear: number | "";
  graduationYearSource?: string | null;
  educationLevel: EducationLevel | "";
  educationLevelSource?: string | null;
  careerStage?: string | null;
  preferredLocations: string[];
  salaryMin: number | "";
  salaryMax: number | "";
  salaryCurrency: string;
  jobTypes: JobTypePref[];
  workModes: WorkModePref[];
}

const EDUCATION: { value: EducationLevel; label: string }[] = [
  { value: "high_school", label: "High school (12th)" },
  { value: "diploma", label: "Diploma / associate" },
  { value: "bachelor", label: "Bachelor's" },
  { value: "master", label: "Master's" },
  { value: "doctorate", label: "Doctorate" },
];
const JOB_TYPES: { value: JobTypePref; label: string }[] = [
  { value: "full_time", label: "Full-time" },
  { value: "internship", label: "Internship" },
  { value: "part_time", label: "Part-time" },
  { value: "contract", label: "Contract" },
  { value: "temporary", label: "Temporary" },
];
const WORK_MODES: { value: WorkModePref; label: string }[] = [
  { value: "onsite", label: "On-site" },
  { value: "hybrid", label: "Hybrid" },
  { value: "remote", label: "Remote" },
];
const CURRENCIES = ["INR", "USD", "EUR", "GBP", "CAD", "AUD", "SGD", "NZD", "ZAR", "BRL", "MXN", "PLN", "CHF"];
const STAGE_TEXT: Record<string, string> = {
  student_final: "Final-year student",
  student_early: "Student",
  fresher: "Recent graduate",
  experienced: "Experienced",
};

function SourceTag({ source }: { source?: string | null }) {
  if (source !== "resume") return null;
  return (
    <span className="ml-1.5 rounded bg-sky-500/10 px-1.5 py-0.5 text-[10px] font-medium text-sky-300">from resume</span>
  );
}

function toggle<T>(list: T[], value: T): T[] {
  return list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
}

export default function EligibilityPreferencesSection({
  value,
  onChange,
}: {
  value: EligibilityPrefs;
  onChange: (patch: Partial<EligibilityPrefs>) => void;
}) {
  const [place, setPlace] = useState("");
  const addPlace = () => {
    const p = place.trim();
    if (p && !value.preferredLocations.some((x) => x.toLowerCase() === p.toLowerCase())) {
      onChange({ preferredLocations: [...value.preferredLocations, p] });
    }
    setPlace("");
  };
  const thisYear = new Date().getFullYear();
  const salaryInvalid =
    value.salaryMin !== "" && value.salaryMax !== "" && Number(value.salaryMin) > Number(value.salaryMax);

  return (
    <section className="space-y-6 rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-6 backdrop-blur">
      <div>
        <h2 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
          <GraduationCap className="h-5 w-5 text-teal-400" />
          Eligibility
        </h2>
        <p className="mt-1 text-xs text-zinc-500">
          Filled in from your resume. Used to rank live jobs (education and graduation year are matching criteria);
          your career stage never hides jobs from you.
          {value.careerStage && STAGE_TEXT[value.careerStage] && (
            <> Current stage: <span className="text-zinc-300">{STAGE_TEXT[value.careerStage]}</span>.</>
          )}
        </p>
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <label className="block">
            <span className="text-xs font-medium text-zinc-400">
              Graduation year (expected or completed)
              <SourceTag source={value.graduationYearSource} />
            </span>
            <input
              type="number"
              min={1950}
              max={thisYear + 8}
              value={value.graduationYear}
              onChange={(e) =>
                onChange({
                  graduationYear: e.target.value === "" ? "" : Number(e.target.value),
                  graduationYearSource: "user",
                })
              }
              placeholder={String(thisYear)}
              className="mt-1 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 focus:border-teal-500 focus:outline-none"
            />
          </label>
          <label className="block">
            <span className="text-xs font-medium text-zinc-400">
              Highest education
              <SourceTag source={value.educationLevelSource} />
            </span>
            <select
              value={value.educationLevel}
              onChange={(e) =>
                onChange({ educationLevel: e.target.value as EducationLevel | "", educationLevelSource: "user" })
              }
              className="mt-1 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 focus:border-teal-500 focus:outline-none"
            >
              <option value="">Not set</option>
              {EDUCATION.map((e) => (
                <option key={e.value} value={e.value}>
                  {e.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <div className="border-t border-zinc-800/70 pt-6">
        <h2 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
          <Target className="h-5 w-5 text-teal-400" />
          Job preferences
        </h2>
        <p className="mt-1 text-xs text-zinc-500">
          Live jobs are searched in each of your preferred locations and ranked partly on how well they suit these
          preferences.
        </p>

        <div className="mt-4">
          <span className="text-xs font-medium text-zinc-400">Preferred locations</span>
          <div className="mt-1 flex gap-2">
            <div className="relative flex-1">
              <MapPin className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-zinc-500" />
              <input
                value={place}
                onChange={(e) => setPlace(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    addPlace();
                  }
                }}
                placeholder="City or country, e.g. Bengaluru, Pune, Berlin"
                className="block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 pl-9 pr-3 text-sm text-zinc-100 focus:border-teal-500 focus:outline-none"
              />
            </div>
            <button
              type="button"
              onClick={addPlace}
              disabled={!place.trim()}
              className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-3 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-40"
            >
              <Plus className="h-3.5 w-3.5" /> Add
            </button>
          </div>
          {value.preferredLocations.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {value.preferredLocations.map((p) => (
                <span
                  key={p}
                  className="inline-flex items-center gap-1 rounded-full bg-teal-500/10 px-2.5 py-0.5 text-xs text-teal-300 ring-1 ring-inset ring-teal-500/30"
                >
                  {p}
                  <button
                    type="button"
                    aria-label={`Remove ${p}`}
                    onClick={() => onChange({ preferredLocations: value.preferredLocations.filter((x) => x !== p) })}
                    className="hover:text-zinc-100"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-[1fr_1fr_8rem]">
          <label className="block">
            <span className="text-xs font-medium text-zinc-400">Expected salary from (per year)</span>
            <input
              type="number"
              min={0}
              value={value.salaryMin}
              onChange={(e) => onChange({ salaryMin: e.target.value === "" ? "" : Number(e.target.value) })}
              className="mt-1 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 focus:border-teal-500 focus:outline-none"
            />
          </label>
          <label className="block">
            <span className="text-xs font-medium text-zinc-400">to</span>
            <input
              type="number"
              min={0}
              value={value.salaryMax}
              onChange={(e) => onChange({ salaryMax: e.target.value === "" ? "" : Number(e.target.value) })}
              className="mt-1 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 focus:border-teal-500 focus:outline-none"
            />
          </label>
          <label className="block">
            <span className="text-xs font-medium text-zinc-400">Currency</span>
            <select
              value={value.salaryCurrency}
              onChange={(e) => onChange({ salaryCurrency: e.target.value })}
              className="mt-1 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 focus:border-teal-500 focus:outline-none"
            >
              {CURRENCIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
        </div>
        {salaryInvalid && <p className="mt-1 text-xs text-rose-400">The lower bound is above the upper bound.</p>}

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <fieldset>
            <legend className="text-xs font-medium text-zinc-400">Job types</legend>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {JOB_TYPES.map((t) => (
                <ToggleChip
                  key={t.value}
                  label={t.label}
                  on={value.jobTypes.includes(t.value)}
                  onClick={() => onChange({ jobTypes: toggle(value.jobTypes, t.value) })}
                />
              ))}
            </div>
          </fieldset>
          <fieldset>
            <legend className="text-xs font-medium text-zinc-400">Work arrangement</legend>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {WORK_MODES.map((m) => (
                <ToggleChip
                  key={m.value}
                  label={m.label}
                  on={value.workModes.includes(m.value)}
                  onClick={() => onChange({ workModes: toggle(value.workModes, m.value) })}
                />
              ))}
            </div>
          </fieldset>
        </div>
      </div>
    </section>
  );
}

function ToggleChip({ label, on, onClick }: { label: string; on: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onClick}
      className={`rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset transition-colors ${
        on
          ? "bg-teal-500/15 text-teal-200 ring-teal-500/40"
          : "bg-zinc-900 text-zinc-400 ring-zinc-700 hover:text-zinc-200"
      }`}
    >
      {label}
    </button>
  );
}

"use client";

import { useQuery } from "@tanstack/react-query";
import { getSkills } from "@/lib/api";
import type { ProficiencyLevel, Skill } from "@/lib/types";

const LEVELS: { value: ProficiencyLevel; label: string }[] = [
  { value: "beginner", label: "Beginner" },
  { value: "intermediate", label: "Intermediate" },
  { value: "advanced", label: "Advanced" },
  { value: "expert", label: "Expert" },
];

/**
 * Level a candidate needs in one skill. Candidates are compared on their
 * MCQ-verified level, or the level their experience implies when not
 * verified. "From role level" lets the job's seniority decide.
 */
export function RequiredLevelSelect({
  value,
  onChange,
  skill,
}: {
  value: ProficiencyLevel | null | undefined;
  onChange: (level: ProficiencyLevel | null) => void;
  skill: string;
}) {
  return (
    <label className="flex items-center gap-2 text-xs text-zinc-400">
      <span>Level needed:</span>
      <select
        value={value ?? ""}
        onChange={(e) => onChange((e.target.value || null) as ProficiencyLevel | null)}
        aria-label={`Level needed in ${skill}`}
        title="Compared with the candidate's verified level, or the level their experience implies"
        className="rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-200 focus:border-teal-500 focus:outline-none"
      >
        <option value="">From role level</option>
        {LEVELS.map((l) => (
          <option key={l.value} value={l.value}>
            {l.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Skill-name suggestions for a typed prefix (two or more characters). */
export function useSkillSuggestions(term: string): Skill[] {
  const q = term.trim();
  const { data } = useQuery({
    queryKey: ["skill-suggestions", q.toLowerCase()],
    queryFn: () => getSkills(q),
    enabled: q.length > 1,
    staleTime: 5 * 60_000,
    retry: false,
  });
  return q.length > 1 ? (data ?? []) : [];
}

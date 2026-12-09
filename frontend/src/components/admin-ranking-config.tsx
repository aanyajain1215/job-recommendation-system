"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, RotateCcw, Save, SlidersHorizontal } from "lucide-react";
import { toast } from "sonner";
import { getRankingConfig, putRankingConfig } from "@/lib/api";
import type { ExternalRankingConfig, RankingConfigResponse } from "@/lib/types";
import { CRITERION_LABEL } from "@/components/match-breakdown";

const PREFERENCE_NAME: Record<string, string> = {
  location: "Location",
  salary: "Salary vs expectation",
  work_mode: "Work mode",
  job_type: "Job type",
};

/**
 * Admin control for external (Adzuna) ranking. Only the agreed criteria are
 * listed; each one scales its learned contribution (1 = as learned, 0 = off).
 * The weights themselves come from the trained models, not from this panel.
 */
export default function AdminRankingConfig({ token }: { token: string }) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["admin-ranking-config"],
    queryFn: () => getRankingConfig(token),
  });

  return (
    <section className="rounded-2xl border border-zinc-800/80 bg-zinc-900/40 p-5 lg:col-span-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-zinc-300">
          <SlidersHorizontal className="h-4 w-4 text-teal-400" />
          Adzuna job ranking
        </h2>
        {data && (
          <span
            className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
              data.criteria_ranker_available ? "bg-teal-500/10 text-teal-300" : "bg-amber-500/10 text-amber-300"
            }`}
          >
            {data.criteria_ranker_available ? "learned model loaded" : "model not installed"}
          </span>
        )}
      </div>
      <p className="mt-2 text-xs leading-relaxed text-zinc-500">
        The weight of each criterion is learned from data. Here you can scale a criterion&apos;s learned
        contribution (1.0 = as learned, 0 = ignore it). Native jobs are not affected: they use the recruiter
        model and each posting&apos;s required levels.
      </p>
      {isLoading && <Loader2 className="mt-4 h-4 w-4 animate-spin text-zinc-500" />}
      {error && <p className="mt-4 text-xs text-rose-400">{(error as Error).message}</p>}
      {data && <ConfigForm key={JSON.stringify(data.config)} data={data} token={token} />}
    </section>
  );
}

function ConfigForm({ data, token }: { data: RankingConfigResponse; token: string }) {
  const qc = useQueryClient();
  const [draft, setDraft] = useState<ExternalRankingConfig>(data.config);
  const importance = data.learned?.importance_by_criterion ?? null;
  const metrics = data.learned?.test_metrics ?? null;
  const learnedThreshold = data.learned?.strong_match_threshold ?? null;

  const save = useMutation({
    mutationFn: (cfg: ExternalRankingConfig) => putRankingConfig(cfg, token),
    onSuccess: () => {
      toast.success("Ranking settings saved");
      qc.invalidateQueries({ queryKey: ["admin-ranking-config"] });
    },
    onError: (e: Error) => toast.error(e.message),
  });

  const setMult = (group: "fit_multipliers" | "preference_multipliers", key: string, value: number) =>
    setDraft((d) => ({ ...d, [group]: { ...d[group], [key]: value } }));

  const row = (group: "fit_multipliers" | "preference_multipliers", key: string, label: string) => {
    const value = draft[group][key] ?? 1;
    const imp = group === "fit_multipliers" && importance ? importance[key] : undefined;
    return (
      <div key={key} className="grid grid-cols-[minmax(0,1fr)_8rem_3rem] items-center gap-3 text-xs">
        <div className="min-w-0">
          <div className="truncate text-zinc-200">{label}</div>
          {imp !== undefined && (
            <div className="text-[10px] text-zinc-500">learned importance {(imp * 100).toFixed(1)}%</div>
          )}
        </div>
        <input
          type="range"
          min={0}
          max={data.max_multiplier}
          step={0.1}
          value={value}
          aria-label={`${label} multiplier`}
          onChange={(e) => setMult(group, key, Number(e.target.value))}
          className="accent-teal-400"
        />
        <span className="text-right font-mono text-zinc-300">{value.toFixed(1)}×</span>
      </div>
    );
  };

  const thresholdPct = draft.strong_fit_threshold === null ? "" : Math.round(draft.strong_fit_threshold * 100);

  return (
    <div className="mt-4 space-y-5">
      <div className="grid gap-6 md:grid-cols-2">
        <div className="space-y-2.5">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Fit criteria</h3>
          {data.fit_criteria.map((k) => row("fit_multipliers", k, CRITERION_LABEL[k] ?? k))}
        </div>
        <div className="space-y-2.5">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Seeker preferences</h3>
          <label className="flex items-center gap-2 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={draft.use_preference}
              onChange={(e) => setDraft((d) => ({ ...d, use_preference: e.target.checked }))}
              className="accent-teal-400"
            />
            Combine fit with the chance the seeker would apply
          </label>
          {data.preference_criteria.map((k) => row("preference_multipliers", k, PREFERENCE_NAME[k] ?? k))}
          <div className="pt-2 text-xs">
            <label className="text-zinc-300" htmlFor="strong-threshold">
              Strong-match cut-off (fit %)
            </label>
            <div className="mt-1 flex items-center gap-2">
              <input
                id="strong-threshold"
                type="number"
                min={1}
                max={99}
                placeholder={learnedThreshold !== null ? `${Math.round(learnedThreshold * 100)} (learned)` : "learned"}
                value={thresholdPct}
                onChange={(e) =>
                  setDraft((d) => ({
                    ...d,
                    strong_fit_threshold: e.target.value === "" ? null : Number(e.target.value) / 100,
                  }))
                }
                className="w-36 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-200"
              />
              <span className="text-[11px] text-zinc-500">empty = threshold chosen on validation data</span>
            </div>
          </div>
        </div>
      </div>

      {(metrics || data.preference_model_provenance) && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-950/40 p-3 text-[11px] text-zinc-500">
          {data.learned?.model && <p className="mb-1 text-zinc-400">Fit model: {data.learned.model}</p>}
          {metrics && (
            <p>
              Fit model test results:{" "}
              {Object.entries(metrics)
                .map(([k, v]) => `${k.replace(/_/g, " ")} ${typeof v === "number" ? v.toFixed(3) : v}`)
                .join(" · ")}
            </p>
          )}
          {data.preference_model_provenance && <p className="mt-1">Preference model: {data.preference_model_provenance}</p>}
        </div>
      )}

      <div className="flex flex-wrap justify-end gap-2">
        <button
          type="button"
          onClick={() => setDraft(data.defaults)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset to learned
        </button>
        <button
          type="button"
          onClick={() => save.mutate(draft)}
          disabled={save.isPending}
          className="inline-flex items-center gap-1.5 rounded-lg bg-teal-500 px-4 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-teal-400 disabled:opacity-50"
        >
          {save.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
          Save
        </button>
      </div>
    </div>
  );
}

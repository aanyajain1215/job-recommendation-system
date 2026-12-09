"use client";

import { useState } from "react";
import { FileText } from "lucide-react";
import { toast } from "sonner";
import { fetchApplicantResume } from "@/lib/api";

/**
 * "View resume" for an employer looking at an application. The download needs
 * the Bearer token, which a plain <a href> can't send, so the file is fetched
 * and opened as a blob in a new tab.
 */
export function ApplicantResumeButton({
  applicationId,
  token,
}: {
  applicationId: string;
  token: string | null;
}) {
  const [loading, setLoading] = useState(false);

  const open = async () => {
    if (!token) return;
    const tab = window.open("", "_blank"); // open now, while it's still a user gesture
    setLoading(true);
    try {
      const { blob } = await fetchApplicantResume(applicationId, token);
      const url = URL.createObjectURL(blob);
      if (tab) tab.location.href = url;
      else window.location.assign(url);
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (e) {
      tab?.close();
      toast.error(e instanceof Error ? e.message : "Could not open the resume");
    } finally {
      setLoading(false);
    }
  };

  return (
    <button
      type="button"
      onClick={open}
      disabled={loading}
      className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900/60 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-60"
    >
      <FileText className="h-3.5 w-3.5" />
      {loading ? "Opening..." : "View resume"}
    </button>
  );
}

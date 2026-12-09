"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import { ArrowRight } from "lucide-react";
import { AuthShell, authButtonClass, authInputClass, authLabelClass } from "@/components/auth-shell";

/** Demo accounts that exist on the deployed backend. */
const DEMO_PASSWORD = "Password123!";
const DEMO_ACCOUNTS = [
  { label: "Job seeker", hint: "Aanya", email: "aanya.seeker@example.com" },
  { label: "Employer", hint: "TechNova Labs", email: "recruiter@technova.io" },
];

export default function LoginPage() {
  const router = useRouter();
  const { login } = useAuth();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setIsSubmitting(true);

    try {
      const signedIn = await login({ email, password });
      // Admins monitor the marketplace; they never land in a tenant workspace.
      router.push(signedIn.role === "admin" ? "/admin" : "/dashboard");
    } catch (err: unknown) {
      if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("An unexpected error occurred.");
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const fillQuickCredentials = (demoEmail: string, demoPass: string) => {
    setEmail(demoEmail);
    setPassword(demoPass);
    setError(null);
  };

  return (
    <AuthShell
      title="Welcome back"
      subtitle="Sign in to see your ranked matches and skill gaps."
      footer={
        <>
          New here?{" "}
          <Link href="/register" className="font-medium text-zinc-100 underline decoration-zinc-700 underline-offset-4 hover:decoration-zinc-100">
            Create an account
          </Link>
        </>
      }
    >
      {error && (
        <div role="alert" className="mb-5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3.5 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      <form className="space-y-5" onSubmit={handleSubmit}>
        <div>
          <label htmlFor="email" className={authLabelClass}>Email</label>
          <input
            id="email"
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="name@example.com"
            className={authInputClass}
          />
        </div>

        <div>
          <label htmlFor="password" className={authLabelClass}>Password</label>
          <input
            id="password"
            type="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
            className={authInputClass}
          />
        </div>

        <button type="submit" disabled={isSubmitting} className={authButtonClass}>
          {isSubmitting ? (
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-zinc-950 border-t-transparent" />
          ) : (
            <>
              Sign in
              <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
            </>
          )}
        </button>
      </form>

      <div className="mt-8">
        <div className="flex items-center gap-3">
          <span className="h-px flex-1 bg-zinc-800" />
          <span className="eyebrow">Demo accounts</span>
          <span className="h-px flex-1 bg-zinc-800" />
        </div>
        <div className="mt-4 grid grid-cols-2 gap-2">
          {DEMO_ACCOUNTS.map((d) => (
            <button
              key={d.email}
              type="button"
              onClick={() => fillQuickCredentials(d.email, DEMO_PASSWORD)}
              className={`rounded-lg border px-2 py-2.5 text-left transition-colors ${
                email === d.email
                  ? "border-zinc-100 bg-zinc-900"
                  : "border-zinc-800 bg-zinc-900 hover:border-zinc-700"
              }`}
            >
              <span className="block text-sm font-medium text-zinc-100">{d.label}</span>
              <span className="mt-0.5 block truncate text-xs text-zinc-500">{d.hint}</span>
            </button>
          ))}
        </div>
      </div>
    </AuthShell>
  );
}

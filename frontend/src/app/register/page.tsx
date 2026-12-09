"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import { ArrowRight, Check } from "lucide-react";
import { AuthShell, authButtonClass, authInputClass, authLabelClass } from "@/components/auth-shell";

export default function RegisterPage() {
  const router = useRouter();
  const { register } = useAuth();

  const [role, setRole] = useState<"job_seeker" | "employer">("job_seeker");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [firstName, setFirstName] = useState("");
  const [lastName, setLastName] = useState("");
  const [companyName, setCompanyName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }

    if (role === "employer" && !companyName.trim()) {
      setError("Please enter your company name.");
      return;
    }

    setIsSubmitting(true);

    try {
      await register({
        email,
        password,
        role,
        first_name: firstName.trim() || undefined,
        last_name: lastName.trim() || undefined,
        company_name: role === "employer" ? companyName.trim() : undefined,
      });
      router.push("/dashboard");
    } catch (err: unknown) {
      if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("An unexpected registration error occurred.");
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const roleOption = (value: "job_seeker" | "employer", title: string, body: string) => {
    const active = role === value;
    return (
      <button
        type="button"
        role="radio"
        aria-checked={active}
        onClick={() => setRole(value)}
        className={`relative rounded-xl border p-4 text-left transition-colors ${
          active ? "border-zinc-100 bg-zinc-900" : "border-zinc-800 bg-zinc-900 hover:border-zinc-700"
        }`}
      >
        <span
          className={`absolute right-3.5 top-3.5 flex h-4 w-4 items-center justify-center rounded-full border transition-colors ${
            active ? "border-zinc-100 bg-zinc-100" : "border-zinc-700"
          }`}
        >
          {active && <Check className="h-2.5 w-2.5 stroke-[3] text-zinc-950" />}
        </span>
        <span className="block text-[15px] font-medium text-zinc-100">{title}</span>
        <span className="mt-1 block pr-4 text-sm leading-snug text-zinc-500">{body}</span>
      </button>
    );
  };

  return (
    <AuthShell
      title="Create your account"
      subtitle="Takes a minute. No questionnaire — you go straight to your dashboard."
      footer={
        <>
          Already have an account?{" "}
          <Link href="/login" className="font-medium text-zinc-100 underline decoration-zinc-700 underline-offset-4 hover:decoration-zinc-100">
            Sign in
          </Link>
        </>
      }
    >
      {error && (
        <div role="alert" className="mb-5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3.5 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div role="radiogroup" aria-label="Account type" className="grid grid-cols-2 gap-3">
        {roleOption("job_seeker", "I'm job hunting", "Ranked matches and skill gaps")}
        {roleOption("employer", "I'm hiring", "Post roles, review applicants")}
      </div>

      <form className="mt-6 space-y-5" onSubmit={handleSubmit}>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label htmlFor="first" className={authLabelClass}>First name</label>
            <input id="first" type="text" autoComplete="given-name" value={firstName} onChange={(e) => setFirstName(e.target.value)} placeholder="Rohan" className={authInputClass} />
          </div>
          <div>
            <label htmlFor="last" className={authLabelClass}>Last name</label>
            <input id="last" type="text" autoComplete="family-name" value={lastName} onChange={(e) => setLastName(e.target.value)} placeholder="Sharma" className={authInputClass} />
          </div>
        </div>

        {role === "employer" && (
          <div>
            <label htmlFor="company" className={authLabelClass}>Company name</label>
            <input id="company" type="text" autoComplete="organization" required value={companyName} onChange={(e) => setCompanyName(e.target.value)} placeholder="Acme Technologies" className={authInputClass} />
          </div>
        )}

        <div>
          <label htmlFor="email" className={authLabelClass}>Email</label>
          <input id="email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="name@example.com" className={authInputClass} />
        </div>

        <div>
          <label htmlFor="password" className={authLabelClass}>
            Password <span className="font-normal text-zinc-500">· at least 8 characters</span>
          </label>
          <input id="password" type="password" autoComplete="new-password" required minLength={8} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="••••••••" className={authInputClass} />
        </div>

        <button type="submit" disabled={isSubmitting} className={authButtonClass}>
          {isSubmitting ? (
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-zinc-950 border-t-transparent" />
          ) : (
            <>
              Create account
              <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
            </>
          )}
        </button>
      </form>
    </AuthShell>
  );
}

"use client";

import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import { LogOut, Menu, Plus, X } from "lucide-react";
import { Wordmark } from "@/components/brand-mark";

type NavItem = { href: string; label: string; match: (p: string) => boolean };

const SEEKER_NAV: NavItem[] = [
  { href: "/jobs", label: "Find jobs", match: (p) => p.startsWith("/jobs") },
  { href: "/recommendations", label: "Matches", match: (p) => p === "/recommendations" },
  { href: "/copilot", label: "Copilot", match: (p) => p === "/copilot" },
  { href: "/careers", label: "Careers", match: (p) => p === "/careers" || p.startsWith("/roadmap") },
  { href: "/saved", label: "Saved", match: (p) => p === "/saved" },
  { href: "/profile", label: "Profile", match: (p) => p === "/profile" },
];

const EMPLOYER_NAV: NavItem[] = [
  { href: "/hiring", label: "Overview", match: (p) => p === "/hiring" },
  { href: "/hiring/postings", label: "Postings", match: (p) => p.startsWith("/hiring/postings") },
  { href: "/hiring/company", label: "Company", match: (p) => p === "/hiring/company" },
];

const PUBLIC_NAV: NavItem[] = [
  { href: "/jobs", label: "Find jobs", match: (p) => p.startsWith("/jobs") },
];

const ADMIN_NAV: NavItem[] = [
  { href: "/admin", label: "Console", match: (p) => p === "/admin" },
  { href: "/jobs", label: "Listings", match: (p) => p.startsWith("/jobs") },
];

const ROLE_LABEL: Record<string, string> = {
  employer: "Employer",
  admin: "Admin",
  job_seeker: "Job seeker",
};

function initials(first?: string | null, last?: string | null, email?: string) {
  const a = (first || "").trim()[0];
  const b = (last || "").trim()[0];
  if (a) return `${a}${b ?? ""}`.toUpperCase();
  return (email || "?")[0].toUpperCase();
}

export function Navbar() {
  const pathname = usePathname();
  const { user, logout, isLoading } = useAuth();
  // The menu remembers the path it was opened on, so navigating closes it.
  const [openOnPath, setOpenOnPath] = useState<string | null>(null);
  const mobileOpen = openOnPath === pathname;

  const items =
    user?.role === "employer"
      ? EMPLOYER_NAV
      : user?.role === "job_seeker"
        ? SEEKER_NAV
        : user?.role === "admin"
          ? ADMIN_NAV
          : PUBLIC_NAV;

  const displayName = user?.profile?.first_name || user?.email.split("@")[0];

  return (
    <header className="sticky top-0 z-40 w-full border-b border-zinc-800 bg-zinc-950/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-6 px-4 sm:px-6 lg:px-8">
        <div className="flex min-w-0 items-center gap-8">
          <Link href="/" className="shrink-0" aria-label="JobRec home">
            <Wordmark />
          </Link>

          <nav className="hidden h-16 items-stretch gap-1 lg:flex">
            {items.map((item) => {
              const active = item.match(pathname);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className={`relative flex items-center px-2.5 text-sm transition-colors ${
                    active ? "font-semibold text-zinc-100" : "font-normal text-zinc-500 hover:text-zinc-100"
                  }`}
                >
                  {item.label}
                  {active && <span className="absolute inset-x-2.5 -bottom-px h-[2px] rounded-full bg-zinc-100" />}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {isLoading ? (
            <div className="h-8 w-28 animate-pulse rounded-full bg-zinc-800" />
          ) : user ? (
            <>
              {user.role === "employer" && (
                <Link
                  href="/jobs/new"
                  className="mr-1 hidden h-8 items-center gap-1.5 rounded-full bg-zinc-100 px-3.5 text-[13px] font-medium text-zinc-950 transition-colors hover:bg-zinc-300 sm:inline-flex"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Post a job
                </Link>
              )}

              <Link
                href={user.role === "employer" ? "/hiring" : "/dashboard"}
                className="group flex items-center gap-2.5 rounded-full py-1 pl-1 pr-3 transition-colors hover:bg-zinc-800/60"
              >
                <span className="flex h-7 w-7 items-center justify-center rounded-full bg-zinc-100 text-[11px] font-semibold text-zinc-950">
                  {initials(user.profile?.first_name, user.profile?.last_name, user.email)}
                </span>
                <span className="hidden flex-col leading-tight sm:flex">
                  <span className="max-w-[140px] truncate text-[13px] font-medium text-zinc-100">{displayName}</span>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                    {ROLE_LABEL[user.role] ?? user.role}
                  </span>
                </span>
              </Link>

              <button
                onClick={logout}
                title="Sign out"
                aria-label="Sign out"
                className="inline-flex h-8 w-8 items-center justify-center rounded-full text-zinc-500 transition-colors hover:bg-zinc-800/60 hover:text-zinc-100"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </>
          ) : (
            <>
              <Link
                href="/login"
                className="inline-flex h-8 items-center rounded-full px-3 text-sm font-normal text-zinc-400 transition-colors hover:text-zinc-100"
              >
                Sign in
              </Link>
              <Link
                href="/register"
                className="inline-flex h-8 items-center rounded-full bg-zinc-100 px-4 text-sm font-medium text-zinc-950 transition-colors hover:bg-zinc-300"
              >
                Get started
              </Link>
            </>
          )}

          <button
            type="button"
            onClick={() => setOpenOnPath(mobileOpen ? null : pathname)}
            aria-label="Toggle navigation menu"
            aria-expanded={mobileOpen}
            className="inline-flex h-8 w-8 items-center justify-center rounded-full text-zinc-400 hover:bg-zinc-800/60 hover:text-zinc-100 lg:hidden"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <div className="border-t border-zinc-800 bg-zinc-950 px-4 py-2 lg:hidden">
          <nav className="flex flex-col">
            {items.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className={`border-b border-zinc-800 py-3 text-[15px] last:border-0 ${
                  item.match(pathname) ? "font-semibold text-zinc-100" : "font-normal text-zinc-400"
                }`}
              >
                {item.label}
              </Link>
            ))}
            {user?.role === "employer" && (
              <Link href="/jobs/new" className="py-3 text-[15px] font-semibold text-zinc-100">
                Post a job
              </Link>
            )}
          </nav>
        </div>
      )}
    </header>
  );
}

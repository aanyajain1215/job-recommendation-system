"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BrandMark } from "@/components/brand-mark";

/** Pages that own the full viewport (chat, auth) render without a footer. */
const BARE_ROUTES = ["/copilot", "/login", "/register"];

export function SiteFooter() {
  const pathname = usePathname();
  if (BARE_ROUTES.some((r) => pathname.startsWith(r))) return null;

  return (
    <footer className="mt-16 border-t border-zinc-800">
      <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-8 text-sm text-zinc-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
        <div className="flex items-center gap-2.5">
          <BrandMark className="h-6 w-6" />
          <span className="text-zinc-400">
            JobRec — find jobs that match your skills.
          </span>
        </div>
        <nav className="flex flex-wrap gap-x-5 gap-y-1">
          <Link href="/jobs" className="font-normal hover:text-zinc-100">
            Jobs
          </Link>
          <Link href="/recommendations" className="font-normal hover:text-zinc-100">
            Matches
          </Link>
          <Link href="/hiring" className="font-normal hover:text-zinc-100">
            For employers
          </Link>
        </nav>
      </div>
    </footer>
  );
}

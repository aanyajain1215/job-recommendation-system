import { Suspense } from "react";
import JobsSearch from "./jobs-search";

/**
 * Find Jobs. The search UI reads its state from the URL (useSearchParams),
 * so it renders inside a Suspense boundary: required for prerendering.
 */
export default function JobsPage() {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
          <div className="h-8 w-48 animate-pulse rounded bg-zinc-800" />
        </div>
      }
    >
      <JobsSearch />
    </Suspense>
  );
}

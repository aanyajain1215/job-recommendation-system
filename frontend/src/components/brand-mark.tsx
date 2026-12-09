/**
 * JobRec mark: an ink tile with a lime "rank bar" — three bars of
 * descending length, the top one highlighted, i.e. a ranked list.
 */
export function BrandMark({ className = "h-7 w-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#141413" />
      <rect x="8" y="9" width="16" height="3.2" rx="1.6" fill="#d8f45a" />
      <rect x="8" y="14.4" width="11.5" height="3.2" rx="1.6" fill="#f6f5f1" opacity="0.9" />
      <rect x="8" y="19.8" width="7" height="3.2" rx="1.6" fill="#f6f5f1" opacity="0.55" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <BrandMark className="h-7 w-7" />
      <span className="text-[17px] font-semibold tracking-tight text-zinc-100">JobRec</span>
    </span>
  );
}

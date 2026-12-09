import Link from "next/link";
import { ArrowRight, ArrowUpRight } from "lucide-react";
import { MatchFeed } from "@/components/landing/match-feed";
import { Reveal } from "@/components/landing/reveal";

const delay = (ms: number) => ({ animationDelay: `${ms}ms` });
const tDelay = (ms: number) => ({ transitionDelay: `${ms}ms` });

const primaryButton =
  "press group inline-flex h-11 items-center gap-2 rounded-full bg-zinc-100 pl-5 pr-4 text-[15px] font-medium text-zinc-950 hover:bg-zinc-300";

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export default function Home() {
  return (
    <div className="flex flex-1 flex-col">
      {/* Without JS, scroll-revealed content must still show. */}
      <noscript>
        <style>{`[data-reveal] .reveal-item,[data-reveal] .chat-in{opacity:1!important;transform:none!important}`}</style>
      </noscript>

      {/* Hero */}
      <section className="relative overflow-hidden border-b border-zinc-800">
        <div className="paper-grid pointer-events-none absolute inset-0 [mask-image:linear-gradient(to_bottom,black,transparent_85%)]" />

        <div className="relative mx-auto grid max-w-7xl grid-cols-1 items-center gap-14 px-4 pb-24 pt-16 sm:px-6 lg:grid-cols-[1.1fr_1fr] lg:gap-10 lg:px-8 lg:pb-32 lg:pt-24">
          <div>
            <p className="eyebrow rise">Job matching with the reasons shown</p>

            <h1 className="font-display mt-5 text-[3.25rem] leading-[1.02] text-zinc-100 sm:text-7xl">
              <span className="line-mask">
                <span className="line-in" style={delay(60)}>
                  Jobs ranked for you,
                </span>
              </span>
              <span className="line-mask">
                <span className="line-in italic" style={delay(170)}>
                  <span className="text-zinc-400">and the </span>
                  <span className="marker">reasons why.</span>
                </span>
              </span>
            </h1>

            <p className="rise mt-7 max-w-xl text-[17px] leading-relaxed text-zinc-400" style={delay(380)}>
              JobRec reads your resume, ranks every listing by how well it fits you, and shows
              which skills you already have, which you&apos;re learning and which you&apos;d still need.
            </p>

            <div className="rise mt-9 flex flex-wrap items-center gap-x-6 gap-y-4" style={delay(470)}>
              <Link href="/register" className={primaryButton}>
                Create a free account
                <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
              </Link>
              <Link
                href="/jobs"
                className="inline-flex items-center gap-1 text-[15px] font-medium text-zinc-100 underline decoration-zinc-700 underline-offset-[6px] transition-colors hover:decoration-zinc-100"
              >
                Browse open roles
              </Link>
            </div>

            <p className="rise mt-10 flex items-center gap-2.5 text-sm text-zinc-500" style={delay(560)}>
              <span className="live-dot h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500" />
              Live listings from Adzuna alongside roles posted directly by employers.
            </p>
          </div>

          <div className="rise" style={delay(300)}>
            <MatchFeed />
          </div>
        </div>
      </section>

      {/* How it works */}
      <section className="border-b border-zinc-800">
        <div className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8 lg:py-28">
          <Reveal className="max-w-2xl">
            <p className="eyebrow reveal-item">How it works</p>
            <h2 className="font-display reveal-item mt-4 text-4xl leading-tight text-zinc-100 sm:text-5xl" style={tDelay(80)}>
              From resume to a ranked shortlist, <span className="italic text-zinc-400">in three steps.</span>
            </h2>
          </Reveal>

          <Reveal className="mt-14 grid grid-cols-1 gap-5 lg:grid-cols-3">
            <Step n="01" title="Add your resume" body="Skills are pulled out of your resume automatically, so there's no long form to fill in." at={0}>
              <ResumeScan />
            </Step>
            <Step n="02" title="Every listing gets ranked" body="Each job is scored on how well it fits you, not on when it was posted." at={110}>
              <RankSort />
            </Step>
            <Step n="03" title="See the gap, close it" body="Missing skills come with a short roadmap. Start learning one and your matches update." at={200}>
              <GapClose />
            </Step>
          </Reveal>
        </div>
      </section>

      {/* Copilot */}
      <section className="border-b border-zinc-800">
        <Reveal className="mx-auto grid max-w-7xl grid-cols-1 items-center gap-12 px-4 py-20 sm:px-6 lg:grid-cols-2 lg:px-8 lg:py-24">
          <div>
            <p className="eyebrow reveal-item">Career Copilot</p>
            <h2 className="font-display reveal-item mt-4 text-4xl leading-tight text-zinc-100 sm:text-5xl" style={tDelay(80)}>
              Prefer to ask in plain English?
            </h2>
            <p className="reveal-item mt-5 max-w-lg text-[17px] leading-relaxed text-zinc-400" style={tDelay(160)}>
              Copilot answers with the same ranking and skill-gap tools behind your feed, and quotes their numbers
              instead of making them up.
            </p>
            <div className="reveal-item mt-8" style={tDelay(240)}>
              <Link
                href="/copilot"
                className="group inline-flex items-center gap-1.5 text-[15px] font-medium text-zinc-100 underline decoration-zinc-700 underline-offset-[6px] transition-colors hover:decoration-zinc-100"
              >
                Open Copilot
                <ArrowUpRight className="h-4 w-4 transition-transform duration-200 group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
              </Link>
            </div>
          </div>

          <CopilotChat />
        </Reveal>
      </section>

      {/* Audiences */}
      <section>
        <Reveal className="mx-auto grid max-w-7xl grid-cols-1 gap-5 px-4 py-20 sm:px-6 lg:grid-cols-2 lg:px-8 lg:py-24">
          <div className="reveal-item flex flex-col rounded-2xl border border-zinc-800 bg-zinc-900 p-8 sm:p-10">
            <p className="eyebrow">For job seekers</p>
            <h3 className="font-display mt-4 text-3xl leading-tight text-zinc-100 sm:text-4xl">
              Know where you stand before you apply.
            </h3>
            <ul className="mt-8 space-y-3.5 text-[15px] text-zinc-300">
              <Bullet>A skill gap on every listing, live ones included</Bullet>
              <Bullet>Set target roles if you&apos;re switching fields, and matches follow your goals</Bullet>
              <Bullet>Roadmaps and resume tailoring for any job</Bullet>
            </ul>
            <div className="mt-auto pt-10">
              <Link href="/register" className={primaryButton}>
                Find your matches
                <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
              </Link>
            </div>
          </div>

          <div className="reveal-item flex flex-col rounded-2xl bg-[#141413] p-8 text-[#f6f5f1] sm:p-10" style={tDelay(110)}>
            <p className="eyebrow !text-[#9c978b]">For employers</p>
            <h3 className="font-display mt-4 text-3xl leading-tight !text-[#f6f5f1] sm:text-4xl">
              See who fits, and why, before you screen.
            </h3>
            <ul className="mt-8 space-y-3.5 text-[15px] text-[#d3cfc5]">
              <Bullet dark>Post, edit and close roles; move applicants from applied to hired</Bullet>
              <Bullet dark>Talent matching ranks candidates against each posting</Bullet>
              <Bullet dark>A hiring funnel across all postings, plus insights and what-if analysis</Bullet>
            </ul>
            <div className="mt-auto pt-10">
              <Link
                href="/register"
                className="press group inline-flex h-11 items-center gap-2 rounded-full bg-[#d8f45a] pl-5 pr-4 text-[15px] font-medium text-[#141413] hover:brightness-95"
              >
                Start hiring
                <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
              </Link>
            </div>
          </div>
        </Reveal>
      </section>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Pieces                                                              */
/* ------------------------------------------------------------------ */

function Bullet({ children, dark = false }: { children: React.ReactNode; dark?: boolean }) {
  return (
    <li className="flex gap-3">
      <span className={`mt-[9px] h-1.5 w-1.5 shrink-0 rounded-full ${dark ? "bg-[#d8f45a]" : "bg-zinc-100"}`} />
      <span>{children}</span>
    </li>
  );
}

function Step({
  n,
  title,
  body,
  at,
  children,
}: {
  n: string;
  title: string;
  body: string;
  at: number;
  children: React.ReactNode;
}) {
  return (
    <div className="reveal-item flex flex-col rounded-2xl border border-zinc-800 bg-zinc-900 p-6 sm:p-7" style={tDelay(at)}>
      <div className="flex h-48 flex-col justify-center rounded-xl border border-zinc-800 bg-zinc-950/50 p-5">
        {children}
      </div>
      <p className="mt-6 font-mono text-xs text-zinc-500">{n}</p>
      <h3 className="mt-1.5 text-lg font-semibold text-zinc-100">{title}</h3>
      <p className="mt-2 text-[15px] leading-relaxed text-zinc-400">{body}</p>
    </div>
  );
}

/** 01: skills light up as the resume is read. */
function ResumeScan() {
  const hl = (word: string, i: number) => (
    <span className="scan-hl font-medium text-zinc-100" style={{ "--d": `${500 + i * 160}ms` } as React.CSSProperties}>
      {word}
    </span>
  );
  return (
    <div>
      <p className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">resume.pdf</p>
      <p className="mt-3 text-[14px] leading-7 text-zinc-400">
        Built a {hl("React", 0)} + {hl("TypeScript", 1)} dashboard for store managers. Wrote {hl("SQL", 2)} pipelines
        in {hl("Python", 3)} and shipped them with {hl("Docker", 4)}.
      </p>
      <p className="chat-in mt-3 text-xs font-medium text-emerald-300" style={tDelay(1400)}>
        5 skills found
      </p>
    </div>
  );
}

/** 02: rows re-sort from "newest first" into rank order; the rank column stays put. */
const RANK_ROWS = [
  { role: "Backend Engineer", score: "0.41", from: 0, to: 2 },
  { role: "ML Engineer", score: "0.86", from: 1, to: 0 },
  { role: "Data Analyst", score: "0.68", from: 2, to: 1 },
  { role: "QA Engineer", score: "0.22", from: 3, to: 3 },
];

function RankSort() {
  return (
    <div>
      <p className="grid font-mono text-[11px] uppercase tracking-wider text-zinc-500">
        <span className="swap-a" style={tDelay(800)}>Sorted by: newest</span>
        <span className="swap-b" style={tDelay(800)}>Sorted by: fit for you</span>
      </p>
      <div className="mt-3 flex gap-3">
        <ol className="w-4 shrink-0 font-mono text-xs text-zinc-500">
          {RANK_ROWS.map((_, i) => (
            <li key={i} className="flex h-8 items-center">{i + 1}</li>
          ))}
        </ol>
        <div className="relative h-32 flex-1">
          {RANK_ROWS.map((r, i) => (
            <div
              key={r.role}
              className="rank-row absolute inset-x-0 top-0 h-8 py-[3px]"
              style={{ "--from": r.from, "--to": r.to, transitionDelay: `${800 + i * 60}ms` } as React.CSSProperties}
            >
              <div className="flex h-full items-center justify-between rounded-md border border-zinc-800 bg-zinc-900 px-2.5 text-[13px]">
                <span className="text-zinc-200">{r.role}</span>
                <span className="tabular font-mono text-xs text-zinc-500">{r.score}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/** 03: a roadmap draws in, and the missing skill turns into one you're learning. */
function GapClose() {
  return (
    <div>
      <p className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">Data Analyst · Brightline</p>
      <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[13px] font-medium">
        <span className="rounded-md bg-emerald-500/10 px-2 py-0.5 text-emerald-300">SQL</span>
        <span className="rounded-md bg-emerald-500/10 px-2 py-0.5 text-emerald-300">Python</span>
        <span className="grid">
          <span className="swap-a rounded-md border border-dashed border-rose-300/40 bg-rose-500/10 px-2 py-0.5 text-rose-300" style={tDelay(1700)}>
            Tableau · missing
          </span>
          <span className="swap-b rounded-md bg-amber-500/15 px-2 py-0.5 text-amber-300" style={tDelay(1700)}>
            Tableau · learning
          </span>
        </span>
      </div>
      <div className="draw-x mt-5" style={tDelay(700)}>
        <div className="flex items-center text-[11px] text-zinc-500">
          {["Basics", "Dashboards", "Project"].map((s, i) => (
            <div key={s} className="flex flex-1 items-center">
              <span className={`h-2 w-2 shrink-0 rounded-full ${i === 0 ? "bg-zinc-100" : "border border-zinc-600 bg-zinc-900"}`} />
              {i < 2 && <span className="h-px flex-1 bg-zinc-700" />}
            </div>
          ))}
        </div>
        <div className="mt-2 flex text-[11px] text-zinc-500">
          {["Basics", "Dashboards", "Project"].map((s) => (
            <span key={s} className="flex-1">{s}</span>
          ))}
        </div>
      </div>
    </div>
  );
}

/** A short example exchange: question, a beat of typing, then the answer. */
function CopilotChat() {
  return (
    <div className="reveal-item rounded-2xl border border-zinc-800 bg-zinc-900 p-5 shadow-xl sm:p-6" style={tDelay(120)}>
      <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
        <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">Copilot · example</span>
      </div>
      <div className="mt-5 space-y-4 text-[15px]">
        <div className="chat-in ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-zinc-100 px-4 py-2.5 text-zinc-950" style={tDelay(400)}>
          What should I learn next for data analyst roles?
        </div>
        <div className="grid">
          <div className="chat-typing col-start-1 row-start-1 flex h-10 w-16 items-center justify-center gap-1 self-start rounded-2xl rounded-bl-md border border-zinc-800 bg-zinc-950/50">
            {[0, 1, 2].map((i) => (
              <span key={i} className="h-1.5 w-1.5 rounded-full bg-zinc-500" style={{ animationDelay: `${600 + i * 140}ms` }} />
            ))}
          </div>
          <div
            className="chat-in col-start-1 row-start-1 max-w-[90%] rounded-2xl rounded-bl-md border border-zinc-800 bg-zinc-950/50 px-4 py-3 leading-relaxed text-zinc-300"
            style={tDelay(2000)}
          >
            <span className="font-medium text-zinc-100">Tableau.</span> It&apos;s the gap in 3 of your top 5 data
            matches, and you already have the SQL and Python it builds on. The roadmap takes about three weeks.
          </div>
        </div>
      </div>
    </div>
  );
}

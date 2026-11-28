"use client";

import React, { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import {
  fetchMyResume,
  getMyProfile,
  getSkills,
  reparseResume,
  updateMyProfile,
  uploadResume,
} from "@/lib/api";
import {
  EducationItem,
  ExperienceItem,
  ProfileDetail,
  ProfileSkillItem,
  Skill,
} from "@/lib/types";
import Link from "next/link";
import {
  BadgeCheck,
  Briefcase,
  CheckCircle2,
  FileCheck,
  GraduationCap,
  Plus,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
  Upload,
  User as UserIcon,
} from "lucide-react";
import CareerGoalsSection from "@/components/career-goals-section";

/** Server-side limits from ProfileUpdateRequest, enforced client-side so an
 *  over-long parsed value can never 422 the Save. */
const LIMITS = { firstName: 100, lastName: 100, headline: 255, location: 150, phone: 50 } as const;

/** Legacy resume-parse rows store a single graduation `year`; map it into the
 *  form's end_year slot. Extra keys (e.g. duration_years) are preserved. */
const normalizeEducation = (e: EducationItem): EducationItem => ({
  ...e,
  degree: e.degree || "",
  institution: e.institution || "",
  field_of_study: e.field_of_study ?? "",
  start_year: e.start_year ?? null,
  end_year: e.end_year ?? e.year ?? null,
});

const normalizeExperience = (w: ExperienceItem): ExperienceItem => ({
  ...w,
  title: w.title || "",
  company: w.company || "",
  location: w.location ?? "",
  start_date: w.start_date ?? "",
  end_date: w.end_date ?? "",
  description: w.description ?? "",
});

export default function ProfilePage() {
  const router = useRouter();
  const { user, token, isLoading: isAuthLoading } = useAuth();

  const [profile, setProfile] = useState<ProfileDetail | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isAutofilling, setIsAutofilling] = useState(false);
  const [message, setMessage] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Form states
  const [firstName, setFirstName] = useState("");
  const [lastName, setLastName] = useState("");
  const [headline, setHeadline] = useState("");
  const [bio, setBio] = useState("");
  const [location, setLocation] = useState("");
  const [phone, setPhone] = useState("");
  const [yearsOfExp, setYearsOfExp] = useState<number | "">("");

  // Career goals (role/domain switchers)
  const [targetRoles, setTargetRoles] = useState<string[]>([]);
  const [careerInterests, setCareerInterests] = useState<string[]>([]);
  const [learningSkills, setLearningSkills] = useState<string[]>([]);

  // Skills
  const [skills, setSkills] = useState<ProfileSkillItem[]>([]);
  const [skillSearch, setSkillSearch] = useState("");
  const [suggestedSkills, setSuggestedSkills] = useState<Skill[]>([]);

  // Education & Experience
  const [education, setEducation] = useState<EducationItem[]>([]);
  const [experience, setExperience] = useState<ExperienceItem[]>([]);

  useEffect(() => {
    if (!isAuthLoading && !user) {
      router.push("/login");
      return;
    }

    if (token) {
      getMyProfile(token)
        .then((data) => {
          setProfile(data);
          setFirstName(data.first_name || "");
          setLastName(data.last_name || "");
          setHeadline(data.headline || "");
          setBio(data.bio || "");
          setLocation(data.location || "");
          setPhone(data.phone || "");
          setYearsOfExp(data.years_of_experience ?? "");
          setSkills(data.skills || []);
          setEducation(data.education || []);
          setExperience(data.work_experience || []);
          setTargetRoles(data.target_roles || []);
          setCareerInterests(data.career_interests || []);
          setLearningSkills(data.learning_skills || []);
        })
        .catch((err) => {
          setMessage({ type: "error", text: err.message });
        })
        .finally(() => setIsLoading(false));
    }
  }, [user, token, isAuthLoading, router]);

  // Autocomplete skills search
  useEffect(() => {
    if (skillSearch.trim().length > 1) {
      getSkills(skillSearch.trim()).then((items) => setSuggestedSkills(items));
    } else {
      setSuggestedSkills([]);
    }
  }, [skillSearch]);

  const handleAddSkill = (skillName: string, category?: string | null) => {
    const trimmed = skillName.trim();
    if (!trimmed) return;
    if (skills.some((s) => s.skill_name.toLowerCase() === trimmed.toLowerCase())) {
      setSkillSearch("");
      setSuggestedSkills([]);
      return;
    }

    setSkills([
      ...skills,
      {
        skill_name: trimmed,
        category: category || undefined,
        proficiency_level: "intermediate",
        years_of_experience: 2,
      },
    ]);
    setSkillSearch("");
    setSuggestedSkills([]);
  };

  const handleRemoveSkill = (indexToRemove: number) => {
    setSkills(skills.filter((_, idx) => idx !== indexToRemove));
  };

  const handleUpdateSkill = (
    index: number,
    field: "proficiency_level" | "years_of_experience",
    value: unknown
  ) => {
    const updated = [...skills];
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    updated[index] = { ...updated[index], [field]: value as any };
    setSkills(updated);
  };

  const handleAddEducation = () => {
    setEducation([
      ...education,
      { degree: "", institution: "", field_of_study: "", start_year: 2020, end_year: 2024 },
    ]);
  };

  const handleAddExperience = () => {
    setExperience([
      ...experience,
      { title: "", company: "", location: "", start_date: "", end_date: "", description: "" },
    ]);
  };

  /** Map a parsed profile response into the editable form. Only fields the
   *  parser actually found are overwritten; every manual edit survives and
   *  nothing is persisted until the user presses "Save Profile". */
  const applyAutofill = (data: ProfileDetail) => {
    const af = (data.parsed_resume_data?.autofill ?? {}) as Record<string, unknown>;
    const str = (v: unknown): string | null =>
      typeof v === "string" && v.trim() ? v.trim() : null;

    const fullName = str(af.full_name);
    if (fullName) {
      const parts = fullName.split(/\s+/);
      setFirstName(parts[0].slice(0, LIMITS.firstName));
      if (parts.length > 1) setLastName(parts.slice(1).join(" ").slice(0, LIMITS.lastName));
    }
    const headlineFromResume = str(af.headline);
    if (headlineFromResume) setHeadline(headlineFromResume.slice(0, LIMITS.headline));
    const summary = str(af.summary);
    if (summary) setBio(summary);
    const loc = str(af.location);
    if (loc) setLocation(loc.slice(0, LIMITS.location));
    const ph = str(af.phone);
    if (ph) setPhone(ph.slice(0, LIMITS.phone));

    if (data.years_of_experience != null) setYearsOfExp(data.years_of_experience);
    if (data.skills?.length) setSkills(data.skills);
    if (data.education?.length) setEducation(data.education.map(normalizeEducation));
    if (data.work_experience?.length) setExperience(data.work_experience.map(normalizeExperience));
  };

  /** Poll the profile until the background parse finishes, then fill the form.
   *  Under LLM_STRICT an AI outage marks the parse "failed" and surfaces here
   *  as an honest error instead of silently degrading. */
  const waitAndAutofill = async () => {
    if (!token) return;
    setIsAutofilling(true);
    setMessage({
      type: "success",
      text:
        "Parsing your resume… the free AI tier can take a minute when it is busy —" +
        " the form fills in as soon as it finishes.",
    });
    try {
      let data = await getMyProfile(token);
      const deadline = Date.now() + 180000;
      for (;;) {
        const latest = data.resumes?.[0];
        if (!latest || latest.parse_status === "parsed") break;
        if (latest.parse_status === "failed") {
          setMessage({
            type: "error",
            text:
              "Resume parsing failed — the AI call did not succeed. Press “Re-parse” to try again" +
              " (or set LLM_STRICT=false in .env to fall back to offline regex parsing).",
          });
          return;
        }
        if (Date.now() > deadline) {
          setMessage({
            type: "error",
            text:
              "Your resume is still being processed. Wait a moment and click Auto-fill again, or try re-uploading the file if it does not finish.",
          });
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 1500));
        data = await getMyProfile(token);
      }
      setProfile(data);
      applyAutofill(data);
      setMessage({
        type: "success",
        text:
          "Auto-filled from your resume. Review the details below and click “Save Profile” to keep your changes.",
      });
    } catch (err) {
      if (err instanceof Error) setMessage({ type: "error", text: err.message });
    } finally {
      setIsAutofilling(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = ""; // allow re-selecting the same file (e.g. after a retry)
    if (!file || !token) return;

    setIsUploading(true);
    setMessage(null);

    try {
      const res = await uploadResume(file, token);
      if (profile) {
        setProfile({ ...profile, resume_url: res.resume_url });
      }
      setMessage({ type: "success", text: `Resume '${file.name}' uploaded — parsing now…` });
    } catch (err: unknown) {
      if (err instanceof Error) {
        setMessage({ type: "error", text: err.message });
      }
      setIsUploading(false);
      return;
    }
    setIsUploading(false);
    await waitAndAutofill();
  };

  /** View (new tab) or download the resume. The file is fetched with the
   *  auth token, because a plain link would be rejected as unauthenticated. */
  const handleResumeFile = async (mode: "view" | "download") => {
    if (!token || !profile?.resume_url) return;
    // Open the tab synchronously so pop-up blockers allow it.
    const tab = mode === "view" ? window.open("", "_blank") : null;
    try {
      const { blob, filename } = await fetchMyResume(profile.resume_url, token);
      const url = URL.createObjectURL(blob);
      if (mode === "view" && tab) {
        tab.location.href = url;
      } else {
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
      }
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (err) {
      tab?.close();
      setMessage({
        type: "error",
        text: err instanceof Error ? err.message : "Could not load the resume",
      });
    }
  };

  /** Auto-fill entry point: no resume on file → open the picker (the upload
   *  flow continues straight into parse+fill); otherwise parse-wait + fill. */
  const handleAutofill = async () => {
    if (isAutofilling || isUploading) return;
    if (!profile?.resume_url) {
      fileInputRef.current?.click();
      return;
    }
    await waitAndAutofill();
  };

  /** Re-run the parse against the stored file — recovery for failed parses and
   *  for resumes parsed before identity extraction existed. */
  const handleReparse = async () => {
    if (!token || isAutofilling || isUploading) return;
    setMessage({ type: "success", text: "Re-parsing your stored resume…" });
    try {
      await reparseResume(token);
    } catch (err: unknown) {
      if (err instanceof Error) setMessage({ type: "error", text: err.message });
      return;
    }
    await waitAndAutofill();
  };

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!token) return;

    setIsSaving(true);
    setMessage(null);

    try {
      const res = await updateMyProfile(
        {
          first_name: firstName,
          last_name: lastName,
          headline,
          bio,
          location,
          phone,
          years_of_experience: yearsOfExp === "" ? null : Number(yearsOfExp),
          skills,
          education,
          work_experience: experience,
          target_roles: targetRoles,
          career_interests: careerInterests,
          learning_skills: learningSkills,
        },
        token
      );
      setProfile(res);
      setMessage({ type: "success", text: "Profile updated successfully!" });
    } catch (err: unknown) {
      if (err instanceof Error) {
        setMessage({ type: "error", text: err.message });
      }
    } finally {
      setIsSaving(false);
    }
  };

  const latestResume = profile?.resumes?.[0];
  const autofillIdentity = profile?.parsed_resume_data?.autofill ?? null;
  const showReparse =
    !!latestResume &&
    (latestResume.parse_status === "failed" ||
      (latestResume.parse_status === "parsed" && !autofillIdentity));
  const parseBusy = isUploading || isAutofilling;

  if (isLoading) {
    return (
      <div className="flex flex-1 items-center justify-center p-12">
        <div className="h-8 w-8 animate-spin rounded-full border-2 border-teal-500 border-t-transparent" />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-5xl px-4 py-10 sm:px-6 lg:px-8">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-zinc-800/80 pb-6">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-zinc-100 flex items-center gap-2">
            <UserIcon className="h-7 w-7 text-teal-400" />
            Profile Builder & Resume
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Add your skills, experience, and resume to improve your AI job matches.
          </p>
        </div>

        <button
          type="button"
          onClick={handleSaveProfile}
          disabled={isSaving}
          className="inline-flex items-center gap-2 rounded-lg bg-teal-500 px-5 py-2.5 text-sm font-semibold text-zinc-950 shadow-md shadow-teal-500/20 hover:bg-teal-400 disabled:opacity-50 active:scale-[0.98] transition-all"
        >
          {isSaving ? (
            <div className="h-4 w-4 animate-spin rounded-full border-2 border-zinc-950 border-t-transparent" />
          ) : (
            <Save className="h-4 w-4" />
          )}
          Save Profile
        </button>
      </div>

      {message && (
        <div
          className={`mt-6 rounded-lg p-4 text-sm ${
            message.type === "success"
              ? "border border-teal-500/30 bg-teal-500/10 text-teal-300"
              : "border border-rose-500/30 bg-rose-500/10 text-rose-300"
          }`}
        >
          {message.text}
        </div>
      )}

      <form onSubmit={handleSaveProfile} className="mt-8 space-y-8">
        {/* Resume Upload Card */}
        <section className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-6 backdrop-blur">
          <h2 className="text-lg font-semibold text-zinc-100 flex items-center gap-2">
            <FileCheck className="h-5 w-5 text-teal-400" />
            Resume Document
          </h2>
          <p className="mt-1 text-xs text-zinc-400">
            Upload a PDF, DOCX, or TXT resume (up to 10MB) to auto-fill your details below with AI. Review everything and click Save Profile when ready.
          </p>

          <div className="mt-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-xl border border-dashed border-zinc-700 bg-zinc-950/40 p-5">
            <div>
              {profile?.resume_url ? (
                <div className="flex flex-wrap items-center gap-2 text-sm text-teal-400 font-medium">
                  <CheckCircle2 className="h-4 w-4" />
                  Resume active on profile
                  {latestResume && (
                    <span className="rounded-full border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[11px] font-normal text-zinc-400">
                      {latestResume.parse_status === "parsing" && "Processing…"}
                      {latestResume.parse_status === "parsed" && "Ready"}
                      {latestResume.parse_status === "failed" && "Parse failed"}
                    </span>
                  )}
                </div>
              ) : (
                <p className="text-sm text-zinc-400">
                  No resume uploaded yet — Auto-fill will ask you to pick one.
                </p>
              )}
              <p className="text-xs text-zinc-500 mt-1">Accepted: .pdf, .docx, .txt (max 10MB)</p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleAutofill}
                disabled={parseBusy}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-500 px-4 py-2 text-sm font-semibold text-zinc-950 shadow-md shadow-teal-500/20 hover:bg-teal-400 disabled:opacity-50 transition-all"
              >
                {isAutofilling ? (
                  <div className="h-4 w-4 animate-spin rounded-full border-2 border-zinc-950 border-t-transparent" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                {isAutofilling ? "Parsing…" : "Auto-fill from resume"}
              </button>

              <label className="cursor-pointer inline-flex items-center gap-2 rounded-lg bg-zinc-800 px-4 py-2 text-sm font-medium text-zinc-200 hover:bg-zinc-700 transition-colors">
                {isUploading ? (
                  <div className="h-4 w-4 animate-spin rounded-full border-2 border-zinc-300 border-t-transparent" />
                ) : (
                  <Upload className="h-4 w-4 text-zinc-400" />
                )}
                <span>{profile?.resume_url ? "Replace Resume" : "Upload New Resume"}</span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.docx,.txt"
                  className="hidden"
                  onChange={handleFileUpload}
                  disabled={parseBusy}
                />
              </label>

              {showReparse && (
                <button
                  type="button"
                  onClick={handleReparse}
                  disabled={parseBusy}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 transition-colors disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${isAutofilling ? "animate-spin" : ""}`} />
                  Re-parse
                </button>
              )}

              {profile?.resume_url && (
                <>
                  <button
                    type="button"
                    onClick={() => handleResumeFile("view")}
                    className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 transition-colors"
                  >
                    View
                  </button>
                  <button
                    type="button"
                    onClick={() => handleResumeFile("download")}
                    className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 transition-colors"
                  >
                    Download
                  </button>
                </>
              )}
            </div>
          </div>
        </section>

        {/* Basic Personal Details */}
        <section className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-6 backdrop-blur">
          <h2 className="text-lg font-semibold text-zinc-100">Basic Information</h2>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
                First name
              </label>
              <input
                type="text"
                value={firstName}
                onChange={(e) => setFirstName(e.target.value)}
                className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
                Last name
              </label>
              <input
                type="text"
                value={lastName}
                onChange={(e) => setLastName(e.target.value)}
                className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="mt-4">
            <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
              Professional Headline
            </label>
            <input
              type="text"
              value={headline}
              onChange={(e) => setHeadline(e.target.value)}
              placeholder="e.g. Senior Full-Stack Engineer | Python, React & Distributed Systems"
              className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
            />
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
                Location
              </label>
              <input
                type="text"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                placeholder="e.g. San Francisco, CA or Remote"
                className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
                Phone Number
              </label>
              <input
                type="tel"
                value={phone}
                onChange={(e) => setPhone(e.target.value)}
                placeholder="+1 (555) 000-0000"
                className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
                Total Years of Experience
              </label>
              <input
                type="number"
                step="0.5"
                min="0"
                value={yearsOfExp}
                onChange={(e) => setYearsOfExp(e.target.value === "" ? "" : Number(e.target.value))}
                placeholder="e.g. 4.5"
                className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="mt-4">
            <label className="block text-xs font-medium uppercase tracking-wider text-zinc-400">
              Professional Summary / Bio
            </label>
            <textarea
              rows={3}
              value={bio}
              onChange={(e) => setBio(e.target.value)}
              placeholder="Share a brief summary of your background and what you are looking for..."
              className="mt-1.5 block w-full rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
            />
          </div>
        </section>

        {/* Skills Taxonomy Tagger */}
        <section className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-6 backdrop-blur">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold text-zinc-100">Skills & Proficiencies</h2>
              <p className="mt-1 text-xs text-zinc-400">
                Used to match your profile with relevant job openings. Add any skill you have —
                including ones that are not on your resume.
              </p>
            </div>
            <span className="text-xs font-medium text-teal-400">
              {skills.length} skills tagged
            </span>
          </div>

          {/* Autocomplete Input */}
          <div className="relative mt-4">
            <div className="flex gap-2">
              <input
                type="text"
                value={skillSearch}
                onChange={(e) => setSkillSearch(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleAddSkill(skillSearch);
                  }
                }}
                placeholder="Search skills (e.g. Python, React, Docker, Machine Learning)..."
                className="block flex-1 rounded-lg border border-zinc-800 bg-zinc-950/70 py-2 px-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-teal-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => handleAddSkill(skillSearch)}
                className="rounded-lg bg-zinc-800 px-4 py-2 text-sm font-medium text-zinc-200 hover:bg-zinc-700 transition-colors"
              >
                Add Skill
              </button>
            </div>

            {/* Dropdown Suggestions */}
            {suggestedSkills.length > 0 && (
              <div className="absolute z-10 mt-1 max-h-48 w-full overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-900 shadow-xl">
                {suggestedSkills.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => handleAddSkill(s.name, s.category)}
                    className="flex w-full items-center justify-between px-3 py-2 text-left text-sm text-zinc-200 hover:bg-teal-500/20 hover:text-zinc-100"
                  >
                    <span>{s.name}</span>
                    <span className="text-xs text-zinc-500 uppercase">{s.category}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Tagged Skills List */}
          <div className="mt-4 space-y-2">
            {skills.map((skill, index) => (
              <div
                key={index}
                className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-lg border border-zinc-800/80 bg-zinc-950/50 p-3"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-sm text-zinc-100">{skill.skill_name}</span>
                  {skill.category && (
                    <span className="rounded bg-zinc-800 px-2 py-0.5 text-[10px] uppercase text-zinc-400">
                      {skill.category}
                    </span>
                  )}
                  {skill.assessed_proficiency_level ? (
                    <span
                      title={
                        skill.assessment_weaknesses?.length
                          ? `Work on: ${skill.assessment_weaknesses.join(", ")}`
                          : "Verified by a Copilot skill assessment"
                      }
                      className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold capitalize text-emerald-300"
                    >
                      <BadgeCheck className="h-3 w-3" /> Verified: {skill.assessed_proficiency_level}
                    </span>
                  ) : null}
                  <Link
                    href={`/copilot?assess=${encodeURIComponent(skill.skill_name)}`}
                    className="text-[11px] font-medium text-teal-400 hover:text-teal-300"
                    title="5 multiple-choice questions at your claimed level in the Copilot (basics, find the output, tricky concepts, pick the right code)"
                  >
                    {skill.assessed_proficiency_level ? "Re-verify" : "Verify level"}
                  </Link>
                </div>

                <div className="flex items-center gap-3">
                  <span className="text-[10px] uppercase tracking-wider text-zinc-500">Claimed</span>
                  <select
                    value={skill.proficiency_level || "intermediate"}
                    onChange={(e) =>
                      handleUpdateSkill(index, "proficiency_level", e.target.value)
                    }
                    className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-200 focus:outline-none"
                  >
                    <option value="beginner">Beginner</option>
                    <option value="intermediate">Intermediate</option>
                    <option value="advanced">Advanced</option>
                    <option value="expert">Expert</option>
                  </select>

                  <div className="flex items-center gap-1 text-xs text-zinc-400">
                    <input
                      type="number"
                      min="0"
                      max="30"
                      value={skill.years_of_experience ?? 2}
                      onChange={(e) =>
                        handleUpdateSkill(index, "years_of_experience", Number(e.target.value))
                      }
                      className="w-12 rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-xs text-zinc-200 text-center focus:outline-none"
                    />
                    <span>yrs</span>
                  </div>

                  <button
                    type="button"
                    onClick={() => handleRemoveSkill(index)}
                    className="p-1 text-zinc-500 hover:text-rose-400 transition-colors"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Career goals: roles wanted, domains, skills being learned */}
        <CareerGoalsSection
          targetRoles={targetRoles}
          setTargetRoles={setTargetRoles}
          interests={careerInterests}
          setInterests={setCareerInterests}
          learning={learningSkills}
          setLearning={setLearningSkills}
          haveSkills={skills.map((s) => s.skill_name)}
        />

        {/* Work Experience */}
        <section className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-6 backdrop-blur">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-zinc-100 flex items-center gap-2">
              <Briefcase className="h-5 w-5 text-teal-400" />
              Work Experience
            </h2>
            <button
              type="button"
              onClick={handleAddExperience}
              className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Position
            </button>
          </div>

          {profile?.experience_summary && (profile.experience_summary.dated_entries > 0 || profile.experience_summary.project_count > 0) && (
            <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 rounded-lg border border-zinc-800 bg-zinc-950/40 px-3 py-2 text-xs text-zinc-400">
              <span>
                Professional: <strong className="text-zinc-200">{profile.experience_summary.professional_years} yrs</strong>
              </span>
              <span>
                Internships: <strong className="text-zinc-200">{profile.experience_summary.internship_years} yrs</strong>
              </span>
              <span>
                Projects: <strong className="text-zinc-200">{profile.experience_summary.project_count}</strong>
              </span>
              {profile.experience_summary.overlap_removed_years > 0 && (
                <span title="Overlapping roles are counted once">
                  Overlap not double-counted: {profile.experience_summary.overlap_removed_years} yrs
                </span>
              )}
              <span className="text-zinc-500">Saved changes update these numbers.</span>
            </div>
          )}

          <div className="mt-4 space-y-4">
            {experience.map((exp, idx) => (
              <div key={idx} className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-4 space-y-3">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-zinc-400">Role #{idx + 1}</span>
                  <button
                    type="button"
                    onClick={() => setExperience(experience.filter((_, i) => i !== idx))}
                    className="text-zinc-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <input
                    type="text"
                    placeholder="Job Title"
                    value={exp.title}
                    onChange={(e) => {
                      const copy = [...experience];
                      copy[idx].title = e.target.value;
                      setExperience(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                  <input
                    type="text"
                    placeholder="Company"
                    value={exp.company}
                    onChange={(e) => {
                      const copy = [...experience];
                      copy[idx].company = e.target.value;
                      setExperience(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <select
                    value={exp.employment_type || ""}
                    onChange={(e) => {
                      const copy = [...experience];
                      copy[idx].employment_type = (e.target.value || null) as ExperienceItem["employment_type"];
                      setExperience(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  >
                    <option value="">Type (auto from title)</option>
                    <option value="full_time">Full-time</option>
                    <option value="part_time">Part-time</option>
                    <option value="internship">Internship</option>
                    <option value="freelance">Freelance / contract</option>
                  </select>
                  <input
                    type="text"
                    placeholder="Technologies used (comma separated)"
                    value={(exp.skills_used || []).join(", ")}
                    onChange={(e) => {
                      const copy = [...experience];
                      copy[idx].skills_used = e.target.value
                        .split(",")
                        .map((v) => v.trimStart())
                        .filter((v, i, arr) => v !== "" || i === arr.length - 1);
                      setExperience(copy);
                    }}
                    onBlur={() => {
                      const copy = [...experience];
                      copy[idx].skills_used = (copy[idx].skills_used || []).map((v) => v.trim()).filter(Boolean);
                      setExperience(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <input
                    type="text"
                    placeholder="Start Date (e.g. 2021-06)"
                    value={exp.start_date || ""}
                    onChange={(e) => {
                      const copy = [...experience];
                      copy[idx].start_date = e.target.value;
                      setExperience(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                  <input
                    type="text"
                    placeholder="End Date (or 'Present')"
                    value={exp.end_date || ""}
                    onChange={(e) => {
                      const copy = [...experience];
                      copy[idx].end_date = e.target.value;
                      setExperience(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                </div>
                <textarea
                  rows={2}
                  placeholder="Key responsibilities and achievements..."
                  value={exp.description || ""}
                  onChange={(e) => {
                    const copy = [...experience];
                    copy[idx].description = e.target.value;
                    setExperience(copy);
                  }}
                  className="w-full rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                />
              </div>
            ))}
          </div>
        </section>

        {/* Education */}
        <section className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-6 backdrop-blur">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-zinc-100 flex items-center gap-2">
              <GraduationCap className="h-5 w-5 text-teal-400" />
              Education
            </h2>
            <button
              type="button"
              onClick={handleAddEducation}
              className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Education
            </button>
          </div>

          <div className="mt-4 space-y-4">
            {education.map((edu, idx) => (
              <div key={idx} className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-4 space-y-3">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-zinc-400">Education #{idx + 1}</span>
                  <button
                    type="button"
                    onClick={() => setEducation(education.filter((_, i) => i !== idx))}
                    className="text-zinc-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <input
                    type="text"
                    placeholder="Degree (e.g. B.S. in Computer Science)"
                    value={edu.degree}
                    onChange={(e) => {
                      const copy = [...education];
                      copy[idx].degree = e.target.value;
                      setEducation(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                  <input
                    type="text"
                    placeholder="Institution (e.g. Stanford University)"
                    value={edu.institution}
                    onChange={(e) => {
                      const copy = [...education];
                      copy[idx].institution = e.target.value;
                      setEducation(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <input
                    type="number"
                    placeholder="Start Year"
                    value={edu.start_year || ""}
                    onChange={(e) => {
                      const copy = [...education];
                      copy[idx].start_year = e.target.value ? Number(e.target.value) : null;
                      setEducation(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                  <input
                    type="number"
                    placeholder="Graduation Year"
                    value={edu.end_year || ""}
                    onChange={(e) => {
                      const copy = [...education];
                      copy[idx].end_year = e.target.value ? Number(e.target.value) : null;
                      setEducation(copy);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-900 p-2 text-sm text-zinc-200 focus:outline-none"
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Bottom Save Action */}
        <div className="flex justify-end pt-4">
          <button
            type="submit"
            disabled={isSaving}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-500 px-6 py-3 text-sm font-semibold text-zinc-950 shadow-md shadow-teal-500/20 hover:bg-teal-400 disabled:opacity-50 active:scale-[0.98] transition-all"
          >
            {isSaving ? (
              <div className="h-4 w-4 animate-spin rounded-full border-2 border-zinc-950 border-t-transparent" />
            ) : (
              <Save className="h-4 w-4" />
            )}
            Save All Changes
          </button>
        </div>
      </form>
    </div>
  );
}

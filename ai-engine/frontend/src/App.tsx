import { useEffect, useState, type FormEvent } from "react";

import * as api from "./api";
import type {
  Job,
  MatchAnalysis,
  MatchHistoryItem,
  ResumeRecord,
  SavedJob,
} from "./api";

type Screen = "workspace" | "resume" | "jobs" | "saved" | "analyses" | "assistant";

const screens: { id: Screen; label: string; number: string }[] = [
  { id: "workspace", label: "Workspace", number: "01" },
  { id: "resume", label: "Resume", number: "02" },
  { id: "jobs", label: "Find roles", number: "03" },
  { id: "saved", label: "Saved jobs", number: "04" },
  { id: "analyses", label: "Match history", number: "05" },
  { id: "assistant", label: "Career assistant", number: "06" },
];

function readCandidateId(): string {
  return window.localStorage.getItem("smartapply.candidateId") ?? "";
}

function App() {
  const [screen, setScreen] = useState<Screen>("workspace");
  const [candidateId, setCandidateId] = useState(readCandidateId);
  const [candidateInput, setCandidateInput] = useState(candidateId);
  const [resume, setResume] = useState<ResumeRecord | null>(null);
  const [uploading, setUploading] = useState(false);
  const [resumeError, setResumeError] = useState("");
  const [query, setQuery] = useState("");
  const [location, setLocation] = useState("");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [searching, setSearching] = useState(false);
  const [jobsError, setJobsError] = useState("");
  const [savedJobs, setSavedJobs] = useState<SavedJob[]>([]);
  const [savedError, setSavedError] = useState("");
  const [history, setHistory] = useState<MatchHistoryItem[]>([]);
  const [historyError, setHistoryError] = useState("");
  const [analysis, setAnalysis] = useState<MatchAnalysis | null>(null);
  const [analysisError, setAnalysisError] = useState("");
  const [workingJobId, setWorkingJobId] = useState("");
  const [question, setQuestion] = useState("");
  const [selectedJobForAssistant, setSelectedJobForAssistant] = useState("");
  const [selectedJobDetails, setSelectedJobDetails] = useState<Job | null>(null);
  const [assistantAnswer, setAssistantAnswer] = useState<api.RagAnswer | null>(null);
  const [assistantLoading, setAssistantLoading] = useState(false);
  const [assistantError, setAssistantError] = useState("");
  const [assistantHistory, setAssistantHistory] = useState<
    { question: string; answer: api.RagAnswer }[]
  >([]);

  useEffect(() => {
    if (!candidateId) return;
    api.getResume(candidateId).then((record) => { if (record) setResume(record); }).catch((error: Error) => {
      setResumeError(error.message);
    });
    if (screen === "saved" || screen === "workspace") {
      api.listSavedJobs(candidateId).then((items) => { if (items) setSavedJobs(items); }).catch((error: Error) => {
        setSavedError(error.message);
      });
    }
    if (screen === "analyses" || screen === "workspace") {
      api.getMatchHistory(candidateId).then((items) => { if (items) setHistory(items); }).catch((error: Error) => {
        setHistoryError(error.message);
      });
    }
  }, [candidateId, screen]);

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const input = form.elements.namedItem("resume") as HTMLInputElement | null;
    const file = input?.files?.[0];
    if (!file) {
      setResumeError("Choose a PDF resume to continue.");
      return;
    }
    setUploading(true);
    setResumeError("");
    try {
      const uploaded = await api.uploadResume(file);
      setResume(uploaded);
      setCandidateId(uploaded.candidate_id);
      setCandidateInput(uploaded.candidate_id);
      window.localStorage.setItem("smartapply.candidateId", uploaded.candidate_id);
      if (uploaded.rag_status === "failed") {
        setResumeError(
          uploaded.indexing_message ??
            "The resume is saved, but RAG indexing did not complete.",
        );
      }
    } catch (error) {
      setResumeError(error instanceof Error ? error.message : "Resume upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleUseCandidate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setResumeError("");
    try {
      const record = await api.getResume(candidateInput.trim());
      setResume(record);
      setCandidateId(record.candidate_id);
      window.localStorage.setItem("smartapply.candidateId", record.candidate_id);
    } catch (error) {
      setResumeError(error instanceof Error ? error.message : "Candidate lookup failed.");
    }
  }

  async function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSearching(true);
    setJobsError("");
    setAnalysis(null);
    try {
      setJobs(await api.searchJobs(query, location));
    } catch (error) {
      setJobsError(error instanceof Error ? error.message : "Job search failed.");
    } finally {
      setSearching(false);
    }
  }

  async function handleSave(jobId: string) {
    if (!candidateId) {
      setJobsError("Upload a resume or load a candidate ID before saving jobs.");
      return;
    }
    setWorkingJobId(jobId);
    setJobsError("");
    try {
      const saved = await api.saveJob(candidateId, jobId);
      setSavedJobs((current) => [
        saved,
        ...current.filter((item) => item.job_id !== saved.job_id),
      ]);
    } catch (error) {
      setJobsError(error instanceof Error ? error.message : "Could not save this job.");
    } finally {
      setWorkingJobId("");
    }
  }

  async function handleRemoveSaved(jobId: string) {
    if (!candidateId) return;
    setWorkingJobId(jobId);
    setSavedError("");
    try {
      await api.removeSavedJob(candidateId, jobId);
      setSavedJobs((current) => current.filter((item) => item.job_id !== jobId));
    } catch (error) {
      setSavedError(error instanceof Error ? error.message : "Could not remove this job.");
    } finally {
      setWorkingJobId("");
    }
  }

  async function handleAnalyze(jobId: string) {
    if (!candidateId) {
      setAnalysisError("Upload a resume or load a candidate ID before analyzing.");
      return;
    }
    setWorkingJobId(jobId);
    setSelectedJobForAssistant(jobId);
    setAnalysisError("");
    setAnalysis(null);
    setSelectedJobDetails(
      jobs.find((job) => job.job_id === jobId) ??
      savedJobs.find((item) => item.job_id === jobId)?.job ??
      null,
    );
    try {
      setAnalysis(await api.analyzeMatch(candidateId, jobId));
    } catch (error) {
      setAnalysisError(error instanceof Error ? error.message : "Match analysis failed.");
    } finally {
      setWorkingJobId("");
    }
  }

  async function handleAskAssistant(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!question.trim()) {
      setAssistantError("Enter a question to continue.");
      return;
    }
    setAssistantLoading(true);
    setAssistantError("");
    setAssistantAnswer(null);
    try {
      const answer = await api.askCareerAssistant(
        question.trim(), candidateId || undefined, selectedJobForAssistant || undefined,
      );
      setAssistantAnswer(answer);
      setAssistantHistory((current) => [
        ...current,
        { question: question.trim(), answer },
      ]);
      setQuestion("");
    } catch (error) {
      setAssistantError(error instanceof Error ? error.message : "The assistant could not answer.");
    } finally {
      setAssistantLoading(false);
    }
  }

  function renderJob(job: Job, saved = false) {
    return (
      <article className="job-card" key={job.job_id}>
        <div className="job-card-top">
          <div className="company-mark" aria-hidden="true">
            {job.company.trim().slice(0, 1).toUpperCase()}
          </div>
          <div className="job-heading">
            <h3>{job.title}</h3>
            <p>
              {job.company}
              {job.location ? ` · ${job.location}` : ""}
            </p>
          </div>
          <span className="source-tag">{job.source}</span>
        </div>
        <p className="job-description">{job.description}</p>
        {job.required_skills.length > 0 && (
          <div className="skill-list" aria-label="Required skills">
            {job.required_skills.slice(0, 6).map((skill) => (
              <span className="skill-chip" key={skill}>{skill}</span>
            ))}
          </div>
        )}
        <div className="job-card-actions">
          {job.apply_url && (
            <a href={job.apply_url} target="_blank" rel="noreferrer">
              View listing <span aria-hidden="true">↗</span>
            </a>
          )}
          <div className="button-row">
            {saved ? (
              <button
                className="button button-quiet"
                disabled={workingJobId === job.job_id}
                onClick={() => void handleRemoveSaved(job.job_id)}
                type="button"
              >
                Remove
              </button>
            ) : (
              <button
                className="button button-quiet"
                disabled={workingJobId === job.job_id}
                onClick={() => void handleSave(job.job_id)}
                type="button"
              >
                Save role
              </button>
            )}
            <button
              className="button button-dark"
              disabled={workingJobId === job.job_id}
              onClick={() => void handleAnalyze(job.job_id)}
              type="button"
            >
              {workingJobId === job.job_id ? "Working..." : "Analyze match"}
            </button>
          </div>
        </div>
      </article>
    );
  }

  const heading = screens.find((item) => item.id === screen)?.label ?? "Workspace";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" onClick={() => setScreen("workspace")}>
          <span className="brand-symbol">S</span>
          <span>smartapply<span className="brand-period">.</span></span>
        </a>
        <div className="topbar-right">
          <span className="environment-label">AI MATCHING WORKSPACE</span>
          <span className="candidate-pill">
            <span className={`status-dot ${candidateId ? "is-ready" : ""}`} />
            {candidateId ? "Candidate connected" : "No candidate loaded"}
          </span>
        </div>
      </header>

      <div className="app-layout">
        <aside className="sidebar" aria-label="Main navigation">
          <p className="nav-caption">YOUR WORKSPACE</p>
          <nav>
            {screens.map((item) => (
              <button
                aria-current={screen === item.id ? "page" : undefined}
                className={`nav-item ${screen === item.id ? "active" : ""}`}
                key={item.id}
                onClick={() => setScreen(item.id)}
                type="button"
              >
                <span className="nav-number">{item.number}</span>
                <span>{item.label}</span>
                {item.id === "saved" && savedJobs.length > 0 && (
                  <span className="nav-count">{savedJobs.length}</span>
                )}
              </button>
            ))}
          </nav>
          <div className="sidebar-note">
            <span className="note-icon">!</span>
            <p>Match scores are experimental and are not validated hiring probabilities.</p>
          </div>
          <div className="sidebar-footer">SMARTAPPLY <span>·</span> STEP 12</div>
        </aside>

        <main className="main-content">
          <div className="page-eyebrow"><span className="eyebrow-line" /> {heading.toUpperCase()}</div>
          <div className="page-title-row">
            <div>
              <h1>{screen === "workspace" ? "Make your next move." : heading}</h1>
              <p className="page-subtitle">
                {screen === "workspace"
                  ? "Bring your experience and the right opportunity together."
                  : screen === "jobs"
                    ? "Search live listings, then compare them with your resume."
                    : screen === "saved"
                      ? "Keep promising roles close while you decide what comes next."
                      : screen === "analyses"
                        ? "Review your previous model results and supporting evidence."
                        : screen === "assistant"
                          ? "Ask questions grounded in your resume and a selected job."
                          : screen === "resume"
                            ? "Review the structured information extracted from your uploaded PDF."
                            : "Search current jobs and compare them with your resume."}
              </p>
            </div>
            {candidateId && (
              <div className="active-candidate">
                <span>ACTIVE CANDIDATE</span>
                <code>{candidateId}</code>
              </div>
            )}
          </div>

          {screen === "workspace" && (
            <>
              <section className="dashboard-stats" aria-label="Workspace summary">
                <article><span>RESUME</span><strong>{resume ? `Ready · ${resume.rag_status}` : "Not loaded"}</strong></article>
                <article><span>SAVED JOBS</span><strong>{savedJobs.length}</strong></article>
                <article><span>RECENT ANALYSES</span><strong>{history.length}</strong></article>
              </section>
              <section className="workspace-grid">
                <article className="panel resume-panel">
                  <div className="panel-heading">
                    <div className="step-badge">01</div>
                    <div><h2>Your resume</h2><p>Build your evidence profile</p></div>
                  </div>
                  <form className="upload-form" onSubmit={(event) => void handleUpload(event)}>
                    <label className="upload-dropzone" htmlFor="resume-file">
                      <span className="upload-icon">↑</span>
                      <strong>Choose a PDF resume</strong>
                      <span>PDF only · Up to 5 MB</span>
                      <input
                        accept="application/pdf"
                        aria-label="Resume PDF"
                        id="resume-file"
                        name="resume"
                        type="file"
                      />
                    </label>
                    <button className="button button-dark button-full" disabled={uploading} type="submit">
                      {uploading ? "Uploading and indexing..." : "Upload resume"}
                    </button>
                  </form>
                  <div className="form-divider"><span>OR</span></div>
                  <form className="candidate-form" onSubmit={(event) => void handleUseCandidate(event)}>
                    <label htmlFor="candidate-id">Load an existing candidate ID</label>
                    <div className="input-button-row">
                      <input
                        id="candidate-id"
                        onChange={(event) => setCandidateInput(event.target.value)}
                        placeholder="candidate-..."
                        value={candidateInput}
                      />
                      <button className="button button-quiet" type="submit">Load</button>
                    </div>
                  </form>
                  {resumeError && <p className="inline-error" role="alert">{resumeError}</p>}
                  {resume && (
                    <div className="resume-summary">
                      <div className="summary-check">✓</div>
                      <div>
                        <strong>{resume.resume.name || resume.filename}</strong>
                        <p>{resume.resume.skills.length} extracted skills · RAG {resume.rag_status}</p>
                      </div>
                    </div>
                  )}
                  <p className="privacy-note">Resume data is stored in your configured MongoDB instance.</p>
                </article>

                <article className="panel search-panel">
                  <div className="panel-heading">
                    <div className="step-badge step-badge-green">02</div>
                    <div><h2>Find your next role</h2><p>Search authorized job listings</p></div>
                  </div>
                  <form className="job-search-form" onSubmit={(event) => void handleSearch(event)}>
                    <label htmlFor="job-query">Role, skill, or keyword</label>
                    <input
                      id="job-query"
                      onChange={(event) => setQuery(event.target.value)}
                      placeholder="e.g. Product designer"
                      value={query}
                    />
                    <label htmlFor="job-location">Location</label>
                    <input
                      id="job-location"
                      onChange={(event) => setLocation(event.target.value)}
                      placeholder="City, region, or remote"
                      value={location}
                    />
                    <button className="button button-green button-full" disabled={searching} type="submit">
                      {searching ? "Searching..." : "Search opportunities"}
                      <span aria-hidden="true">→</span>
                    </button>
                  </form>
                  {jobsError && <p className="inline-error" role="alert">{jobsError}</p>}
                  <div className="search-footnote"><span>↳</span> Results are saved and indexed for evidence-based analysis.</div>
                </article>
              </section>

              <section className="welcome-strip">
                <div className="welcome-icon">✳</div>
                <div>
                  <strong>Evidence before assumptions.</strong>
                  <p>Every match pairs an experimental ML score with resume and job-description evidence.</p>
                </div>
                <button className="text-button" onClick={() => setScreen("jobs")} type="button">
                  Explore roles <span aria-hidden="true">→</span>
                </button>
              </section>
            </>
          )}

          {screen === "resume" && (
            <section className="content-section">
              {!resume ? (
                <EmptyState title="No resume loaded." message="Upload a PDF from your workspace or load an existing candidate ID." />
              ) : (
                <article className="panel resume-details">
                  <div className="section-heading"><div><h2>{resume.resume.name || resume.filename}</h2><p>Uploaded {new Date(resume.uploaded_at).toLocaleString()} · RAG {resume.rag_status}</p></div></div>
                  {resume.resume.professional_summary && <DetailSection title="Professional summary" value={resume.resume.professional_summary} />}
                  <DetailSection title="Skills" value={resume.resume.skills} />
                  <DetailSection title="Education" value={resume.resume.education} />
                  <DetailSection title="Experience" value={resume.resume.experience} />
                  <DetailSection title="Projects" value={resume.resume.projects} />
                  <DetailSection title="Certifications" value={resume.resume.certifications} />
                </article>
              )}
            </section>
          )}

          {screen === "jobs" && (
            <section className="content-section">
              <article className="panel search-toolbar">
                <form className="search-inline" onSubmit={(event) => void handleSearch(event)}>
                  <label>
                    <span>Role or skill</span>
                    <input onChange={(event) => setQuery(event.target.value)} placeholder="Search opportunities" value={query} />
                  </label>
                  <label>
                    <span>Location</span>
                    <input onChange={(event) => setLocation(event.target.value)} placeholder="Any location" value={location} />
                  </label>
                  <button className="button button-dark" disabled={searching} type="submit">
                    {searching ? "Searching..." : "Search"}
                  </button>
                </form>
              </article>
              {jobsError && <p className="inline-error" role="alert">{jobsError}</p>}
              <div className="section-heading">
                <div><h2>Search results</h2><p>{jobs.length ? `${jobs.length} opportunities found` : "Roles will appear here after a search."}</p></div>
              </div>
              {jobs.length ? (
                <div className="job-list">{jobs.map((job) => renderJob(job))}</div>
              ) : (
                <EmptyState title="Your next opportunity starts here." message="Search by role or skill to see current listings. Nothing is preloaded or fabricated." />
              )}
            </section>
          )}

          {screen === "saved" && (
            <section className="content-section">
              <div className="section-heading">
                <div><h2>Saved opportunities</h2><p>{savedJobs.length} saved for this candidate</p></div>
              </div>
              {savedError && <p className="inline-error" role="alert">{savedError}</p>}
              {!candidateId ? (
                <EmptyState title="Load a candidate to see saved jobs." message="Upload a resume or enter an existing candidate ID in your workspace." />
              ) : savedJobs.length ? (
                <div className="job-list">{savedJobs.map((item) => renderJob(item.job, true))}</div>
              ) : (
                <EmptyState title="No saved jobs yet." message="Save a role from your search results and it will be kept here." />
              )}
            </section>
          )}

          {screen === "analyses" && (
            <section className="content-section">
              <div className="section-heading">
                <div><h2>Previous analyses</h2><p>ML predictions paired with retrieved source evidence.</p></div>
              </div>
              {historyError && <p className="inline-error" role="alert">{historyError}</p>}
              {!candidateId ? (
                <EmptyState title="Load a candidate to see match history." message="Analysis history is scoped to the currently loaded candidate ID." />
              ) : history.length ? (
                <div className="history-list">
                  {history.map((item) => (
                    <button
                      className="history-item"
                      key={item.analysis_id}
                      onClick={() => {
                        setAnalysis(item.analysis);
                        setSelectedJobDetails(null);
                        void api.getJob(item.analysis.job_id)
                          .then((record) => setSelectedJobDetails(record.job))
                          .catch((error: Error) => setAnalysisError(error.message));
                      }}
                      type="button"
                    >
                      <span className={`match-indicator ${item.analysis.predicted_match === "Good Match" ? "positive" : ""}`} />
                      <span className="history-job">
                        <strong>{item.analysis.predicted_match}</strong>
                        <small>{item.analysis.job_id} · {item.analysis.selected_model.replace("_", " ")}</small>
                      </span>
                      <span className="history-score">{Math.round(item.analysis.match_probability * 100)}%<small>experimental score</small></span>
                      <time>{new Date(item.analyzed_at).toLocaleDateString()}</time>
                    </button>
                  ))}
                </div>
              ) : (
                <EmptyState title="No analyses to show." message="Analyze a job match and your result will be saved here." />
              )}
            </section>
          )}

          {screen === "assistant" && (
            <section className="content-section assistant-panel panel">
              <div className="section-heading"><div><h2>Ask about your experience</h2><p>Answers use retrieved evidence and show the source chunks.</p></div></div>
              <form className="assistant-form" onSubmit={(event) => void handleAskAssistant(event)}>
                <label htmlFor="assistant-question">Your question</label>
                <textarea id="assistant-question" maxLength={2000} onChange={(event) => setQuestion(event.target.value)} placeholder="Which parts of my experience relate to this role?" value={question} />
                <label htmlFor="assistant-job">Job evidence (optional)</label>
                <select id="assistant-job" onChange={(event) => setSelectedJobForAssistant(event.target.value)} value={selectedJobForAssistant}>
                  <option value="">Resume evidence only</option>
                  {jobs.map((job) => <option key={job.job_id} value={job.job_id}>{job.title} · {job.company}</option>)}
                  {savedJobs.filter((item) => !jobs.some((job) => job.job_id === item.job_id)).map((item) => <option key={item.job_id} value={item.job_id}>{item.job.title} · {item.job.company}</option>)}
                </select>
                <button className="button button-dark" disabled={assistantLoading} type="submit">{assistantLoading ? "Searching evidence..." : "Ask assistant"}</button>
              </form>
              {assistantError && <p className="inline-error" role="alert">{assistantError}</p>}
              {assistantAnswer && <article className="assistant-answer" aria-live="polite"><h3>Grounded answer</h3><p>{assistantAnswer.answer}</p>{assistantAnswer.generation_status === "skipped_no_context" && <p className="warning-banner">There is insufficient retrieved evidence to answer this question.</p>}<h3>Source references</h3>{assistantAnswer.source_references.length ? assistantAnswer.source_references.map((source) => <p className="assistant-source" key={source.chunk_id}><strong>{source.source_type}</strong> · {source.title || source.chunk_id} · <code>{source.chunk_id}</code></p>) : <p className="muted-copy">No source references were found.</p>}</article>}
              {assistantHistory.length > 0 && (
                <div className="assistant-history" aria-label="Current session chat history">
                  <h3>Session questions</h3>
                  {assistantHistory.map((item, index) => (
                    <article className="chat-history-item" key={`${item.question}-${index}`}>
                      <p className="chat-question">You: {item.question}</p>
                      <p className="chat-answer">{item.answer.answer}</p>
                      {item.answer.generation_status === "skipped_no_context" && (
                        <p className="chat-status">Insufficient evidence was retrieved.</p>
                      )}
                    </article>
                  ))}
                </div>
              )}
              {!candidateId && <p className="privacy-note">Load a candidate to include resume evidence. Without one, only the selected job can be used.</p>}
            </section>
          )}

          {analysisError && <p className="inline-error analysis-error" role="alert">{analysisError}</p>}
          {analysis && (
            <section aria-live="polite" className="analysis-panel">
              <div className="analysis-heading">
                <div>
                  <div className="page-eyebrow"><span className="eyebrow-line" /> MATCH ANALYSIS</div>
                  <h2>{analysis.predicted_match}</h2>
                  <p>Job {analysis.job_id} · {analysis.selected_model.replace("_", " ")}</p>
                </div>
                <div className="score-block">
                  <strong>{Math.round(analysis.match_probability * 100)}%</strong>
                  <span>experimental model score</span>
                </div>
              </div>
              <p className="warning-banner"><span>!</span>{analysis.experimental_prediction_warning}</p>
              <div className="analysis-columns">
                <div className="analysis-copy">
                  <h3>Evidence-based explanation</h3>
                  <p>{analysis.explanation}</p>
                  <p className="generation-status">Explanation: {analysis.explanation_generation_status.replace("_", " ")}</p>
                  <h3>Skills in retrieved resume evidence</h3>
                  <div className="skill-list">
                    {analysis.matched_skills.length
                      ? analysis.matched_skills.map((skill) => <span className="skill-chip" key={skill}>{skill}</span>)
                      : <span className="muted-copy">No required skills were confirmed in retrieved evidence.</span>}
                  </div>
                  <h3>Required skills not found</h3>
                  <div className="skill-list">
                    {analysis.missing_required_skills.length
                      ? analysis.missing_required_skills.map((skill) => <span className="skill-chip missing" key={skill}>{skill}</span>)
                      : <span className="muted-copy">No missing skills were asserted.</span>}
                  </div>
                  <h3>Experience comparison</h3>
                  <p>
                    {resume?.resume.experience
                      ? `Resume evidence: ${Array.isArray(resume.resume.experience) ? resume.resume.experience.join(" ") : resume.resume.experience}`
                      : "No structured resume experience was provided."}
                  </p>
                  <p>
                    {selectedJobDetails?.experience_requirements
                      ? `Job requirement: ${selectedJobDetails.experience_requirements}`
                      : "No structured experience requirement was provided by the job source."}
                  </p>
                  <h3>Education comparison</h3>
                  <p>
                    {resume?.resume.education
                      ? `Resume evidence: ${Array.isArray(resume.resume.education) ? resume.resume.education.join(" ") : resume.resume.education}`
                      : "No structured resume education was provided."}
                  </p>
                  <p>
                    {selectedJobDetails?.education_requirements
                      ? `Job requirement: ${selectedJobDetails.education_requirements}`
                      : "No structured education requirement was provided by the job source."}
                  </p>
                </div>
                <div className="evidence-column">
                  <h3>Retrieved source evidence</h3>
                  {[...analysis.resume_evidence, ...analysis.job_evidence].length ? (
                    [...analysis.resume_evidence, ...analysis.job_evidence].map((evidence) => (
                      <article className="evidence-card" key={evidence.chunk_id}>
                        <div><span className={`evidence-type ${evidence.source_type}`}>{evidence.source_type}</span><code>{evidence.chunk_id}</code></div>
                        <p>{evidence.text}</p>
                      </article>
                    ))
                  ) : (
                    <p className="muted-copy">No relevant source chunks were retrieved for this match.</p>
                  )}
                  {analysis.source_references.length > 0 && (
                    <p className="source-count">{analysis.source_references.length} source references preserved</p>
                  )}
                </div>
              </div>
            </section>
          )}

          <footer className="page-footer">
            <span>SmartApply · evidence-grounded job matching</span>
            <span>Experimental ML · human judgment always matters</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

function EmptyState({ title, message }: { title: string; message: string }) {
  return (
    <div className="empty-state">
      <div className="empty-mark">◎</div>
      <h3>{title}</h3>
      <p>{message}</p>
    </div>
  );
}

function DetailSection({ title, value }: { title: string; value?: string | string[] | null }) {
  const content = Array.isArray(value) ? value.join("\n") : value;
  return <section className="resume-detail-section"><h3>{title}</h3><p>{content?.trim() || "No information was extracted for this section."}</p></section>;
}

export default App;

import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
} from "react";

import * as api from "./api";
import type {
  Job,
  MatchAnalysis,
  MatchHistoryItem,
  ResumeRecord,
  SavedJob,
  SourceReference,
} from "./api";

interface Recommendation {
  job: Job;
  analysis?: MatchAnalysis;
  matchError?: string;
}

interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  attachmentName?: string;
  recommendations?: Recommendation[];
  analysis?: MatchAnalysis;
  sources?: SourceReference[];
  insufficientEvidence?: boolean;
}

type UtilityPanel = "saved" | "history" | null;

const QUICK_PROMPTS = [
  "Find suitable jobs for my experience",
  "Analyze my resume",
  "Suggest resume improvements",
  "What skills should I build?",
];

let nextMessageId = 0;

function readCandidateId(): string {
  return window.localStorage.getItem("smartapply.candidateId") ?? "";
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

function resumeSearchQuery(resume: ResumeRecord | null, prompt: string): string {
  const requestedRole = prompt
    .replace(
      /\b(find|search|recommend|show|suitable|matching|match me|jobs?|roles?|opportunities|for my experience|for my profile|for|based on my resume|based on my profile|please|me)\b/gi,
      " ",
    )
    .replace(/\s+/g, " ")
    .trim();

  if (requestedRole.length >= 2) return requestedRole;
  if (resume?.resume.skills.length) return resume.resume.skills.slice(0, 2).join(" ");
  return "";
}

function App() {
  const [candidateId, setCandidateId] = useState(readCandidateId);
  const [candidateInput, setCandidateInput] = useState(candidateId);
  const [resume, setResume] = useState<ResumeRecord | null>(null);
  const [savedJobs, setSavedJobs] = useState<SavedJob[]>([]);
  const [history, setHistory] = useState<MatchHistoryItem[]>([]);
  const [selectedJob, setSelectedJob] = useState<Job | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [attachment, setAttachment] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [profileError, setProfileError] = useState("");
  const [utilityPanel, setUtilityPanel] = useState<UtilityPanel>(null);
  const [showCandidateForm, setShowCandidateForm] = useState(false);
  const [workingJobId, setWorkingJobId] = useState("");
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const conversationEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!candidateId) {
      setResume(null);
      setSavedJobs([]);
      setHistory([]);
      return;
    }

    api.getResume(candidateId)
      .then(setResume)
      .catch((error: Error) => setProfileError(error.message));
    api.listSavedJobs(candidateId)
      .then(setSavedJobs)
      .catch((error: Error) => setProfileError(error.message));
    api.getMatchHistory(candidateId)
      .then(setHistory)
      .catch((error: Error) => setProfileError(error.message));
  }, [candidateId]);

  useEffect(() => {
    if (typeof conversationEndRef.current?.scrollIntoView === "function") {
      conversationEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, busy]);

  function addMessage(message: Omit<ChatMessage, "id">) {
    setMessages((current) => [...current, { ...message, id: ++nextMessageId }]);
  }

  function handleAttachmentChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0] ?? null;
    event.currentTarget.value = "";
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setAttachment(null);
      setProfileError("Choose a PDF resume.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setAttachment(null);
      setProfileError("Resume files must be 5 MB or smaller.");
      return;
    }
    setProfileError("");
    setAttachment(file);
  }

  async function handleLoadCandidate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const requestedId = candidateInput.trim();
    if (!requestedId) {
      setProfileError("Enter a candidate ID to load a saved resume.");
      return;
    }
    setBusy(true);
    setProfileError("");
    try {
      const record = await api.getResume(requestedId);
      setResume(record);
      setCandidateId(record.candidate_id);
      window.localStorage.setItem("smartapply.candidateId", record.candidate_id);
      setShowCandidateForm(false);
      addMessage({
        role: "assistant",
        content: `Your resume is ready, ${record.resume.name || record.filename}. I can analyze it or compare it with current job listings.`,
      });
    } catch (error) {
      setProfileError(errorMessage(error, "Could not load this candidate."));
    } finally {
      setBusy(false);
    }
  }

  async function analyzeJob(
    job: Job,
    currentCandidateId = candidateId,
  ): Promise<MatchAnalysis> {
    if (!currentCandidateId) throw new Error("Upload or load a resume before requesting a match score.");
    const result = await api.analyzeMatch(currentCandidateId, job.job_id);
    setHistory((current) => [
      {
        analysis_id: `current-${Date.now()}`,
        analyzed_at: new Date().toISOString(),
        analysis: result,
      },
      ...current.filter((item) => item.analysis.job_id !== result.job_id),
    ]);
    return result;
  }

  async function findJobs(prompt: string, currentCandidateId = candidateId) {
    const query = resumeSearchQuery(resume, prompt);
    const jobs = await api.searchJobs(query, "");
    if (!jobs.length) {
      addMessage({
        role: "assistant",
        content: "The job provider returned no current listings for that search. Try a broader role or skill.",
      });
      return;
    }

    const recommendations: Recommendation[] = [];
    for (const job of jobs.slice(0, 3)) {
      if (!currentCandidateId) {
        recommendations.push({ job });
        continue;
      }
      try {
        recommendations.push({ job, analysis: await analyzeJob(job, currentCandidateId) });
      } catch (error) {
        recommendations.push({
          job,
          matchError: errorMessage(error, "Match analysis is unavailable."),
        });
      }
    }
    addMessage({
      role: "assistant",
      content: currentCandidateId
        ? `I found ${jobs.length} current listing${jobs.length === 1 ? "" : "s"} and checked the top ${recommendations.length} against your resume using the existing matching model. The first listing is selected for follow-up questions.`
        : `I found ${jobs.length} current listing${jobs.length === 1 ? "" : "s"}. Upload your resume to calculate evidence-backed match scores.`,
      recommendations,
    });
    if (recommendations.length > 0) setSelectedJob(recommendations[0].job);
  }

  async function sendMessage(messageText: string, file = attachment) {
    const prompt = messageText.trim();
    if (busy || (!prompt && !file)) return;
    setBusy(true);
    setProfileError("");
    setInput("");
    setAttachment(null);
    addMessage({
      role: "user",
      content: prompt,
      attachmentName: file?.name,
    });

    let activeCandidateId = candidateId;
    try {
      if (file) {
        const uploaded = await api.uploadResume(file);
        activeCandidateId = uploaded.candidate_id;
        setResume(uploaded);
        setCandidateId(uploaded.candidate_id);
        setCandidateInput(uploaded.candidate_id);
        window.localStorage.setItem("smartapply.candidateId", uploaded.candidate_id);
        addMessage({
          role: "assistant",
          content: uploaded.rag_status === "indexed"
            ? `Resume uploaded and indexed: ${uploaded.filename}. I extracted ${uploaded.resume.skills.length} skills${uploaded.indexed_chunks ? ` and indexed ${uploaded.indexed_chunks} evidence chunks` : ""}. You can ask me to analyze it or find matching jobs.`
            : `Resume uploaded: ${uploaded.filename}. The profile was saved, but resume evidence indexing failed, so evidence-based answers may be unavailable.`,
          attachmentName: uploaded.filename,
        });
        if (!prompt) return;
      }

      const matchRequest = /\b(match score|matching score|why.{0,30}match|match.{0,30}why|missing skills|skill gaps?|analy[sz]e.{0,20}match|how do i match)\b/i.test(prompt);
      const jobSearchRequest = /\b(find|search|recommend|show|suitable|job|jobs|role|roles|opportunit)\b/i.test(prompt);
      const skillGapRequest = /\b(missing skills|skill gaps?)\b/i.test(prompt);
      if (matchRequest && selectedJob && activeCandidateId) {
        try {
          const analysis = await analyzeJob(selectedJob, activeCandidateId);
          addMessage({
            role: "assistant",
            content: `Here is the model analysis for ${selectedJob.title} at ${selectedJob.company}.`,
            analysis,
          });
        } catch (error) {
          addMessage({
            role: "assistant",
            content: errorMessage(error, "Match analysis is unavailable."),
          });
        }
        return;
      }

      if (skillGapRequest && !selectedJob && !jobSearchRequest) {
        addMessage({
          role: "assistant",
          content: "To identify missing required skills, I need a target job description. Ask me to find suitable jobs or include a job in this conversation first.",
        });
        return;
      }

      if (jobSearchRequest || matchRequest) {
        await findJobs(prompt, activeCandidateId);
        return;
      }

      if (!activeCandidateId) {
        addMessage({
          role: "assistant",
          content: "Upload or load your resume first so I can answer using your own experience. I don’t search other candidates’ resume data.",
        });
        return;
      }

      const answer = await api.askCareerAssistant(
        prompt,
        activeCandidateId,
        selectedJob?.job_id,
      );
      addMessage({
        role: "assistant",
        content: answer.answer,
        sources: answer.source_references,
        insufficientEvidence: answer.generation_status === "skipped_no_context",
      });
    } catch (error) {
      addMessage({
        role: "assistant",
        content: errorMessage(error, "I couldn’t complete that request. Please try again."),
      });
    } finally {
      setBusy(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendMessage(input);
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      formRef.current?.requestSubmit();
    }
  }

  async function handleSave(job: Job) {
    if (!candidateId) return;
    setWorkingJobId(job.job_id);
    setProfileError("");
    try {
      const saved = await api.saveJob(candidateId, job.job_id);
      setSavedJobs((current) => [
        saved,
        ...current.filter((item) => item.job_id !== saved.job_id),
      ]);
    } catch (error) {
      setProfileError(errorMessage(error, "Could not save this job."));
    } finally {
      setWorkingJobId("");
    }
  }

  async function handleRemoveSaved(jobId: string) {
    if (!candidateId) return;
    setWorkingJobId(jobId);
    setProfileError("");
    try {
      await api.removeSavedJob(candidateId, jobId);
      setSavedJobs((current) => current.filter((item) => item.job_id !== jobId));
    } catch (error) {
      setProfileError(errorMessage(error, "Could not remove this saved job."));
    } finally {
      setWorkingJobId("");
    }
  }

  async function handleAnalyzeFromCard(job: Job) {
    setBusy(true);
    setSelectedJob(job);
    try {
      const analysis = await analyzeJob(job);
      addMessage({
        role: "assistant",
        content: `Match analysis for ${job.title} at ${job.company}.`,
        analysis,
      });
    } catch (error) {
      addMessage({
        role: "assistant",
        content: errorMessage(error, "Match analysis is unavailable."),
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleHistoryItem(item: MatchHistoryItem) {
    setUtilityPanel(null);
    try {
      const record = await api.getJob(item.analysis.job_id);
      setSelectedJob(record.job);
      addMessage({
        role: "assistant",
        content: `Previous match analysis for ${record.job.title} at ${record.job.company}.`,
        analysis: item.analysis,
      });
    } catch (error) {
      addMessage({
        role: "assistant",
        content: `Previous match analysis for job ${item.analysis.job_id}.`,
        analysis: item.analysis,
      });
      setProfileError(errorMessage(error, "The original job listing could not be loaded."));
    }
  }

  function startNewChat() {
    setMessages([]);
    setSelectedJob(null);
    setInput("");
    setAttachment(null);
    setUtilityPanel(null);
    setProfileError("");
    composerRef.current?.focus();
  }

  const resumeReady = Boolean(resume);

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); startNewChat(); }}>
          <span className="brand-symbol" aria-hidden="true">S</span>
          <span>smartapply<span className="brand-period">.</span></span>
        </a>
        <div className="topbar-tools">
          <span className="candidate-status">
            <span className={`status-dot ${resumeReady ? "is-ready" : ""}`} />
            {resumeReady ? resume?.filename : "Resume not loaded"}
          </span>
          <button
            aria-expanded={utilityPanel === "saved"}
            className="header-button"
            onClick={() => setUtilityPanel((current) => current === "saved" ? null : "saved")}
            type="button"
          >
            Saved <span className="header-count">{savedJobs.length}</span>
          </button>
          <button
            aria-expanded={utilityPanel === "history"}
            className="header-button"
            onClick={() => setUtilityPanel((current) => current === "history" ? null : "history")}
            type="button"
          >
            History
          </button>
          <button
            aria-expanded={showCandidateForm}
            className="header-button"
            onClick={() => setShowCandidateForm((current) => !current)}
            type="button"
          >
            Load ID
          </button>
          <button className="new-chat-button" onClick={startNewChat} type="button">
            <span aria-hidden="true">＋</span> New chat
          </button>
        </div>
      </header>

      {showCandidateForm && (
        <form className="profile-load-panel" onSubmit={(event) => void handleLoadCandidate(event)}>
          <label htmlFor="candidate-id">Load an existing resume</label>
          <div className="connect-row">
            <input
              id="candidate-id"
              onChange={(event) => setCandidateInput(event.target.value)}
              placeholder="candidate-..."
              value={candidateInput}
            />
            <button className="button button-quiet" disabled={busy} type="submit">Load</button>
          </div>
        </form>
      )}

      {utilityPanel && (
        <section className="utility-panel" aria-label={utilityPanel === "saved" ? "Saved jobs" : "Match history"}>
          <div className="utility-heading">
            <h2>{utilityPanel === "saved" ? "Saved jobs" : "Recent match analyses"}</h2>
            <button aria-label="Close panel" onClick={() => setUtilityPanel(null)} type="button">×</button>
          </div>
          {utilityPanel === "saved" ? (
            savedJobs.length ? savedJobs.map((item) => (
              <article className="utility-item" key={item.job_id}>
                <div><strong>{item.job.title}</strong><p>{item.job.company}{item.job.location ? ` · ${item.job.location}` : ""}</p></div>
                <button disabled={workingJobId === item.job_id} onClick={() => void handleRemoveSaved(item.job_id)} type="button">Remove</button>
              </article>
            )) : <p className="utility-empty">Jobs you save from recommendations will appear here.</p>
          ) : (
            history.length ? history.slice(0, 8).map((item) => (
              <button className="history-utility-item" key={item.analysis_id} onClick={() => void handleHistoryItem(item)} type="button">
                <span>{item.analysis.predicted_match}</span>
                <strong>{Math.round(item.analysis.match_probability * 100)}%</strong>
                <small>{new Date(item.analyzed_at).toLocaleDateString()}</small>
              </button>
            )) : <p className="utility-empty">Completed match analyses will appear here.</p>
          )}
        </section>
      )}

      <main className="chat-main">
        <section aria-label="Career assistant conversation" className={`conversation ${messages.length ? "has-messages" : "is-empty"}`}>
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-mark" aria-hidden="true">✳</div>
              <p className="welcome-eyebrow">YOUR AI CAREER ASSISTANT</p>
              <h1>A clearer path to your next role.</h1>
              <p className="welcome-copy">
                Ask about your resume, explore current jobs, or get an evidence-backed match analysis.
              </p>
              <div className="quick-prompts" aria-label="Suggested prompts">
                {QUICK_PROMPTS.map((prompt) => (
                  <button key={prompt} onClick={() => setInput(prompt)} type="button">{prompt}<span aria-hidden="true">↗</span></button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => (
                <article className={`message-row ${message.role}`} key={message.id}>
                  {message.role === "assistant" && <div className="assistant-avatar" aria-hidden="true">✳</div>}
                  <div className="message-content">
                    {message.content && <div className="message-bubble">{message.content}</div>}
                    {message.attachmentName && message.role === "user" && (
                      <div className="message-attachment"><span aria-hidden="true">▤</span>{message.attachmentName}</div>
                    )}
                    {message.recommendations?.map((recommendation) => (
                      <RecommendationCard
                        key={recommendation.job.job_id}
                        recommendation={recommendation}
                        saved={savedJobs.some((item) => item.job_id === recommendation.job.job_id)}
                        busy={busy || workingJobId === recommendation.job.job_id}
                        canMatch={Boolean(candidateId)}
                        onSave={() => void handleSave(recommendation.job)}
                        onAnalyze={() => void handleAnalyzeFromCard(recommendation.job)}
                      />
                    ))}
                    {message.analysis && <AnalysisCard analysis={message.analysis} />}
                    {message.sources && message.sources.length > 0 && (
                      <details className="source-list">
                        <summary>Sources · {message.sources.length}</summary>
                        {message.sources.map((source) => (
                          <div key={source.chunk_id} className="source-item">
                            <span>{source.source_type ?? "document"}</span>
                            {source.title || source.chunk_id}
                            <code>{source.chunk_id}</code>
                          </div>
                        ))}
                      </details>
                    )}
                    {message.insufficientEvidence && (
                      <p className="evidence-notice">There wasn’t enough indexed evidence to answer. Check that the resume is indexed, or try a more specific question.</p>
                    )}
                  </div>
                </article>
              ))}
              {busy && (
                <div className="message-row assistant" aria-live="polite">
                  <div className="assistant-avatar" aria-hidden="true">✳</div>
                  <div className="typing-indicator"><span /><span /><span /></div>
                </div>
              )}
              <div ref={conversationEndRef} />
            </div>
          )}
        </section>
        {profileError && <p className="inline-error profile-error" role="alert">{profileError}</p>}
      </main>

      <div className="composer-dock">
        <form className="composer-form" onSubmit={handleSubmit} ref={formRef}>
          {attachment && (
            <div className="attachment-preview">
              <span className="file-icon" aria-hidden="true">PDF</span>
              <span className="attachment-name">{attachment.name}</span>
              <button aria-label="Remove attached resume" onClick={() => setAttachment(null)} type="button">×</button>
            </div>
          )}
          <div className="composer">
            <button
              aria-label="Attach resume PDF"
              className="attach-button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              type="button"
            >
              <span aria-hidden="true">＋</span>
              <input
                accept="application/pdf,.pdf"
                aria-label="Attach resume PDF"
                onChange={handleAttachmentChange}
                ref={fileInputRef}
                type="file"
              />
            </button>
            <textarea
              aria-label="Message SmartApply"
              maxLength={2000}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder="Message SmartApply..."
              ref={composerRef}
              rows={1}
              value={input}
            />
            <button
              aria-label="Send message"
              className="send-button"
              disabled={busy || (!input.trim() && !attachment)}
              type="submit"
            >
              <span aria-hidden="true">↑</span>
            </button>
          </div>
          <p className="composer-note">
            Match scores are experimental model outputs, not hiring probabilities. Answers use your indexed resume evidence.
          </p>
        </form>
      </div>
    </div>
  );
}

function RecommendationCard({
  recommendation,
  saved,
  busy,
  canMatch,
  onSave,
  onAnalyze,
}: {
  recommendation: Recommendation;
  saved: boolean;
  busy: boolean;
  canMatch: boolean;
  onSave: () => void;
  onAnalyze: () => void;
}) {
  const { job, analysis, matchError } = recommendation;
  return (
    <article className="recommendation-card">
      <div className="recommendation-heading">
        <span className="company-mark" aria-hidden="true">{job.company.trim().slice(0, 1).toUpperCase()}</span>
        <div className="job-heading">
          <h3>{job.title}</h3>
          <p>{job.company}{job.location ? ` · ${job.location}` : ""}</p>
        </div>
        {analysis && (
          <div className="match-score">
            <strong>{Math.round(analysis.match_probability * 100)}%</strong>
            <span>model score</span>
          </div>
        )}
      </div>
      <p className="recommendation-description">{job.description}</p>
      {analysis ? (
        <>
          <p className="match-category">{analysis.predicted_match} <span>· {analysis.selected_model.replace("_", " ")}</span></p>
          <p className="match-explanation">{analysis.explanation}</p>
          {analysis.matched_skills.length > 0 && (
            <div className="skill-list" aria-label="Matched skills">
              {analysis.matched_skills.map((skill) => <span className="skill-chip" key={skill}>{skill}</span>)}
            </div>
          )}
          {analysis.missing_required_skills.length > 0 && (
            <div className="skill-list missing-skills" aria-label="Skills not found in evidence">
              {analysis.missing_required_skills.map((skill) => <span className="skill-chip missing" key={skill}>{skill}</span>)}
            </div>
          )}
          {analysis.source_references.length > 0 && (
            <details className="source-list">
              <summary>Evidence sources · {analysis.source_references.length}</summary>
              {analysis.source_references.map((source) => (
                <div className="source-item" key={source.chunk_id}>
                  <span>{source.source_type}</span>
                  {source.title || source.chunk_id}
                  <code>{source.chunk_id}</code>
                </div>
              ))}
            </details>
          )}
          <details className="score-warning">
            <summary>About this score</summary>
            <p>{analysis.experimental_prediction_warning}</p>
          </details>
        </>
      ) : matchError ? (
        <p className="match-unavailable">Match score unavailable: {matchError}</p>
      ) : (
        <p className="match-unavailable">Upload a resume to calculate a match score for this listing.</p>
      )}
      <div className="recommendation-actions">
        {job.apply_url && <a href={job.apply_url} rel="noreferrer" target="_blank">View listing ↗</a>}
        <button disabled={saved || !canMatch || busy} onClick={onSave} type="button">{saved ? "Saved" : "Save"}</button>
        {canMatch && (
          <button className="analyze-button" disabled={busy} onClick={onAnalyze} type="button">
            {busy ? "Analyzing..." : "Analyze"}
          </button>
        )}
      </div>
    </article>
  );
}

function AnalysisCard({ analysis }: { analysis: MatchAnalysis }) {
  return (
    <article className="analysis-card">
      <div className="analysis-topline">
        <span>{analysis.predicted_match}</span>
        <strong>{Math.round(analysis.match_probability * 100)}%</strong>
        <small>experimental model score</small>
      </div>
      <p className="analysis-model">{analysis.selected_model.replace("_", " ")}</p>
      <p className="analysis-explanation">{analysis.explanation}</p>
      {analysis.matched_skills.length > 0 && (
        <div className="skill-group">
          <span>Supported skills</span>
          <div className="skill-list">{analysis.matched_skills.map((skill) => <span className="skill-chip" key={skill}>{skill}</span>)}</div>
        </div>
      )}
      {analysis.missing_required_skills.length > 0 && (
        <div className="skill-group">
          <span>Required skills not found in available evidence</span>
          <div className="skill-list">{analysis.missing_required_skills.map((skill) => <span className="skill-chip missing" key={skill}>{skill}</span>)}</div>
        </div>
      )}
      <details className="score-warning">
        <summary>Score limitations</summary>
        <p>{analysis.experimental_prediction_warning}</p>
      </details>
      {[...analysis.resume_evidence, ...analysis.job_evidence].length > 0 && (
        <details className="source-list">
          <summary>Retrieved evidence · {[...analysis.resume_evidence, ...analysis.job_evidence].length} chunks</summary>
          {[...analysis.resume_evidence, ...analysis.job_evidence].map((evidence) => (
            <div className="evidence-item" key={evidence.chunk_id}>
              <span className={`evidence-type ${evidence.source_type}`}>{evidence.source_type}</span>
              <p>{evidence.text}</p>
              <code>{evidence.chunk_id}</code>
            </div>
          ))}
        </details>
      )}
    </article>
  );
}

export default App;

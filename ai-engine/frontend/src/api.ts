const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000")
  .replace(/\/+$/, "");

export const API_ENDPOINTS = {
  resumeUpload: "/api/resume/upload",
  resume: (candidateId: string) =>
    `/api/resume/${encodeURIComponent(candidateId)}`,
  jobs: "/api/jobs",
  job: (jobId: string) =>
    `/api/jobs/${encodeURIComponent(jobId)}`,
  savedJobs: (candidateId: string) =>
    `/api/jobs/saved/${encodeURIComponent(candidateId)}`,
  saveJob: (jobId: string) =>
    `/api/jobs/${encodeURIComponent(jobId)}/save`,
  removeSavedJob: (candidateId: string, jobId: string) =>
    `/api/jobs/saved/${encodeURIComponent(candidateId)}/${encodeURIComponent(jobId)}`,
  matchAnalysis: "/api/matching/analyze",
  matchHistory: (candidateId: string) =>
    `/api/matching/history/${encodeURIComponent(candidateId)}`,
  ragAsk: "/api/rag/ask",
} as const;

export type RagStatus = "pending" | "indexed" | "failed";
export type ModelName = "logistic_regression" | "random_forest";
export type MatchCategory = "Good Match" | "Poor Match";

export interface ResumeData {
  name?: string | null;
  email?: string | null;
  phone?: string | null;
  professional_summary?: string | null;
  skills: string[];
  education?: string | string[] | null;
  experience?: string | string[] | null;
  projects?: string | string[] | null;
  certifications?: string | string[] | null;
}

export interface ResumeRecord {
  candidate_id: string;
  filename: string;
  uploaded_at: string;
  rag_status: RagStatus;
  resume: ResumeData;
  indexed_chunks?: number;
  indexing_message?: string | null;
}

export interface Job {
  job_id: string;
  title: string;
  company: string;
  location?: string | null;
  description: string;
  responsibilities?: string | string[] | null;
  required_skills: string[];
  preferred_skills: string[];
  experience_requirements?: string | null;
  education_requirements?: string | null;
  job_type?: string | null;
  apply_url?: string | null;
  source: string;
  posted_date?: string | null;
}

export interface JobRecord {
  job_id: string;
  job: Job;
  created_at: string;
  updated_at: string;
  rag_status: RagStatus;
  indexed_chunks: number;
}

export interface SavedJob {
  candidate_id: string;
  job_id: string;
  saved_at: string;
  job: Job;
  rag_status: RagStatus;
}

export interface MatchEvidence {
  chunk_id: string;
  document_id?: string | null;
  source_type: "resume" | "job";
  text: string;
  similarity: number;
  title?: string | null;
}

export interface SourceReference {
  chunk_id: string;
  document_id?: string | null;
  source_type: "resume" | "job";
  candidate_id?: string | null;
  job_id?: string | null;
  title?: string | null;
}

export interface MatchAnalysis {
  candidate_id: string;
  job_id: string;
  selected_model: ModelName;
  predicted_match: MatchCategory;
  match_probability: number;
  experimental_prediction_warning: string;
  engineered_features: Record<string, number>;
  resume_evidence: MatchEvidence[];
  job_evidence: MatchEvidence[];
  matched_skills: string[];
  missing_required_skills: string[];
  explanation: string;
  explanation_generation_status:
    | "generated"
    | "insufficient_evidence"
    | "unavailable"
    | "failed";
  source_references: SourceReference[];
}

export interface MatchHistoryItem {
  analysis_id: string;
  analyzed_at: string;
  analysis: MatchAnalysis;
}

export interface RagAnswer {
  question: string;
  answer: string;
  retrieved_chunks: {
    chunk_id: string;
    document_id?: string | null;
    chunk_text: string;
    metadata: Record<string, unknown>;
    distance: number;
    similarity: number;
  }[];
  source_references: SourceReference[];
  provider?: string | null;
  model?: string | null;
  generation_status: "generated" | "skipped_no_context";
  retrieval_metadata?: Record<string, unknown>;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`;
    try {
      const payload: unknown = await response.json();
      if (
        typeof payload === "object" &&
        payload !== null &&
        "detail" in payload &&
        typeof payload.detail === "string"
      ) {
        detail = payload.detail;
      }
    } catch {
      detail = `Request failed with status ${response.status}.`;
    }
    throw new Error(detail);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export function uploadResume(file: File): Promise<ResumeRecord> {
  const form = new FormData();
  form.append("file", file);
  return request<ResumeRecord>(API_ENDPOINTS.resumeUpload, {
    method: "POST",
    body: form,
  });
}

export function getResume(candidateId: string): Promise<ResumeRecord> {
  return request<ResumeRecord>(API_ENDPOINTS.resume(candidateId));
}

export function searchJobs(query: string, location: string): Promise<Job[]> {
  const params = new URLSearchParams();
  if (query.trim()) params.set("query", query.trim());
  if (location.trim()) params.set("location", location.trim());
  const suffix = params.size ? `?${params.toString()}` : "";
  return request<Job[]>(`${API_ENDPOINTS.jobs}${suffix}`);
}

export function getJob(jobId: string): Promise<JobRecord> {
  return request<JobRecord>(API_ENDPOINTS.job(jobId));
}

export function saveJob(candidateId: string, jobId: string): Promise<SavedJob> {
  return request<SavedJob>(API_ENDPOINTS.saveJob(jobId), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ candidate_id: candidateId }),
  });
}

export function listSavedJobs(candidateId: string): Promise<SavedJob[]> {
  return request<SavedJob[]>(API_ENDPOINTS.savedJobs(candidateId));
}

export function removeSavedJob(
  candidateId: string,
  jobId: string,
): Promise<void> {
  return request<void>(API_ENDPOINTS.removeSavedJob(candidateId, jobId), {
    method: "DELETE",
  });
}

export function analyzeMatch(
  candidateId: string,
  jobId: string,
  modelName: ModelName = "random_forest",
): Promise<MatchAnalysis> {
  return request<MatchAnalysis>(API_ENDPOINTS.matchAnalysis, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      candidate_id: candidateId,
      job_id: jobId,
      model_name: modelName,
    }),
  });
}

export function getMatchHistory(
  candidateId: string,
): Promise<MatchHistoryItem[]> {
  return request<MatchHistoryItem[]>(
    API_ENDPOINTS.matchHistory(candidateId),
  );
}

export function askCareerAssistant(
  question: string,
  candidateId?: string,
  jobId?: string,
): Promise<RagAnswer> {
  return request<RagAnswer>(API_ENDPOINTS.ragAsk, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      ...(candidateId ? { candidate_id: candidateId } : {}),
      ...(!jobId && candidateId ? { source_type: "resume" } : {}),
      ...(jobId ? { job_id: jobId } : {}),
    }),
  });
}

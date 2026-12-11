import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "./api";
import App from "./App";

vi.mock("./api", () => ({
  analyzeMatch: vi.fn(),
  askCareerAssistant: vi.fn(),
  getJob: vi.fn(),
  getMatchHistory: vi.fn(),
  getResume: vi.fn(),
  listSavedJobs: vi.fn(),
  removeSavedJob: vi.fn(),
  saveJob: vi.fn(),
  searchJobs: vi.fn(),
  uploadResume: vi.fn(),
}));

const resumeRecord: api.ResumeRecord = {
  candidate_id: "candidate-42",
  filename: "resume.pdf",
  uploaded_at: "2026-01-01T00:00:00Z",
  rag_status: "indexed",
  resume: { skills: ["Python", "FastAPI"] },
};

const job: api.Job = {
  job_id: "job-7",
  title: "Backend Engineer",
  company: "Example Co",
  description: "Build backend services using Python and FastAPI.",
  required_skills: ["Python", "FastAPI", "Kubernetes"],
  preferred_skills: [],
  source: "Adzuna",
};

const match: api.MatchAnalysis = {
  candidate_id: "candidate-42",
  job_id: "job-7",
  selected_model: "random_forest",
  predicted_match: "Good Match",
  match_probability: 0.73,
  experimental_prediction_warning: "Experimental model score.",
  engineered_features: {},
  resume_evidence: [],
  job_evidence: [],
  matched_skills: ["Python", "FastAPI"],
  missing_required_skills: ["Kubernetes"],
  explanation: "The resume evidence supports Python and FastAPI.",
  explanation_generation_status: "generated",
  source_references: [],
};

describe("SmartApply career assistant", () => {
  afterEach(() => {
    cleanup();
    window.localStorage.clear();
    vi.clearAllMocks();
  });

  it("starts without fabricated candidate or job records", () => {
    render(<App />);

    expect(screen.getByText("Resume not loaded")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "A clearer path to your next role." })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Attach resume PDF" })).toBeInTheDocument();
    expect(screen.queryByText("Backend Engineer")).not.toBeInTheDocument();
  });

  it("uploads the attached resume and confirms the real filename and indexing result", async () => {
    vi.mocked(api.getResume).mockResolvedValue(resumeRecord);
    vi.mocked(api.listSavedJobs).mockResolvedValue([]);
    vi.mocked(api.getMatchHistory).mockResolvedValue([]);
    vi.mocked(api.uploadResume).mockResolvedValue({
      ...resumeRecord,
      filename: "alex_resume.pdf",
      indexed_chunks: 2,
    });

    render(<App />);
    const file = new File(["%PDF-1.7"], "alex_resume.pdf", { type: "application/pdf" });
    const fileInput = document.querySelector<HTMLInputElement>('input[type="file"]');
    if (!fileInput) throw new Error("Resume upload input was not rendered.");
    fireEvent.change(fileInput, {
      target: { files: [file] },
    });
    expect(screen.getByText("alex_resume.pdf")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText(/Resume uploaded and indexed: alex_resume\.pdf/)).toBeInTheDocument();
    expect(api.uploadResume).toHaveBeenCalledWith(file);
    expect(window.localStorage.getItem("smartapply.candidateId")).toBe("candidate-42");
  });

  it("loads an existing persisted resume from the header action", async () => {
    vi.mocked(api.getResume).mockResolvedValue(resumeRecord);
    vi.mocked(api.listSavedJobs).mockResolvedValue([]);
    vi.mocked(api.getMatchHistory).mockResolvedValue([]);

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Load ID" }));
    fireEvent.change(screen.getByLabelText("Load an existing resume"), {
      target: { value: "candidate-42" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Load" }));

    await waitFor(() => {
      expect(api.getResume).toHaveBeenCalledWith("candidate-42");
      expect(screen.getByText("resume.pdf")).toBeInTheDocument();
    });
  });

  it("gets recommendations and displays only a score returned by match analysis", async () => {
    window.localStorage.setItem("smartapply.candidateId", "candidate-42");
    vi.mocked(api.getResume).mockResolvedValue(resumeRecord);
    vi.mocked(api.listSavedJobs).mockResolvedValue([]);
    vi.mocked(api.getMatchHistory).mockResolvedValue([]);
    vi.mocked(api.searchJobs).mockResolvedValue([job]);
    vi.mocked(api.analyzeMatch).mockResolvedValue(match);

    render(<App />);
    fireEvent.change(screen.getByLabelText("Message SmartApply"), {
      target: { value: "Find suitable jobs for Python" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("73%")).toBeInTheDocument();
    expect(screen.getByText("Kubernetes")).toBeInTheDocument();
    expect(api.searchJobs).toHaveBeenCalledWith("Python", "");
    expect(api.analyzeMatch).toHaveBeenCalledWith("candidate-42", "job-7");
  });

  it("does not invent a match score when the trained model is unavailable", async () => {
    window.localStorage.setItem("smartapply.candidateId", "candidate-42");
    vi.mocked(api.getResume).mockResolvedValue(resumeRecord);
    vi.mocked(api.listSavedJobs).mockResolvedValue([]);
    vi.mocked(api.getMatchHistory).mockResolvedValue([]);
    vi.mocked(api.searchJobs).mockResolvedValue([job]);
    vi.mocked(api.analyzeMatch).mockRejectedValue(
      new Error("The selected trained matching model is unavailable."),
    );

    render(<App />);
    fireEvent.change(screen.getByLabelText("Message SmartApply"), {
      target: { value: "Find suitable jobs for Python" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText(/Match score unavailable: The selected trained matching model is unavailable/)).toBeInTheDocument();
    expect(screen.queryByText(/\d+%/)).not.toBeInTheDocument();
  });

  it("uses candidate-scoped RAG for resume questions", async () => {
    window.localStorage.setItem("smartapply.candidateId", "candidate-42");
    vi.mocked(api.getResume).mockResolvedValue(resumeRecord);
    vi.mocked(api.listSavedJobs).mockResolvedValue([]);
    vi.mocked(api.getMatchHistory).mockResolvedValue([]);
    vi.mocked(api.askCareerAssistant).mockResolvedValue({
      question: "Analyze my resume",
      answer: "The indexed resume evidence lists Python and FastAPI.",
      retrieved_chunks: [],
      source_references: [],
      generation_status: "generated",
    });

    render(<App />);
    fireEvent.change(screen.getByLabelText("Message SmartApply"), {
      target: { value: "Analyze my resume" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("The indexed resume evidence lists Python and FastAPI.")).toBeInTheDocument();
    await waitFor(() => {
      expect(api.askCareerAssistant).toHaveBeenCalledWith(
        "Analyze my resume",
        "candidate-42",
        undefined,
      );
    });
  });

  it("does not query shared resume evidence when no candidate is loaded", async () => {
    render(<App />);
    fireEvent.change(screen.getByLabelText("Message SmartApply"), {
      target: { value: "What skills are in my resume?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText(/Upload or load your resume first/)).toBeInTheDocument();
    expect(api.askCareerAssistant).not.toHaveBeenCalled();
  });
});

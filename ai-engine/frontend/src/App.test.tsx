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

describe("SmartApply workspace", () => {
  afterEach(() => {
    cleanup();
    window.localStorage.clear();
    vi.clearAllMocks();
  });

  it("does not present fabricated candidate or job records", () => {
    render(<App />);

    expect(screen.getByText("No candidate loaded")).toBeInTheDocument();
    expect(screen.getByText("Make your next move.")).toBeInTheDocument();
    expect(screen.getByText("Choose a PDF resume")).toBeInTheDocument();
    expect(screen.queryByText("Python Developer")).not.toBeInTheDocument();
  });

  it("loads an existing candidate record by the user-provided ID", async () => {
    vi.mocked(api.listSavedJobs).mockResolvedValue([]);
    vi.mocked(api.getMatchHistory).mockResolvedValue([]);
    vi.mocked(api.getResume).mockResolvedValue({
      candidate_id: "candidate-42",
      filename: "resume.pdf",
      uploaded_at: "2026-01-01T00:00:00Z",
      rag_status: "indexed",
      resume: { skills: ["Python"] },
    });

    render(<App />);
    fireEvent.change(screen.getByLabelText("Load an existing candidate ID"), {
      target: { value: "candidate-42" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Load" }));

    await waitFor(() => {
      expect(api.getResume).toHaveBeenCalledWith("candidate-42");
      expect(screen.getByText("Candidate connected")).toBeInTheDocument();
    });
  });

  it("reports backend configuration errors rather than showing mock results", async () => {
    vi.mocked(api.searchJobs).mockRejectedValue(
      new Error("Adzuna API credentials are not configured."),
    );

    render(<App />);
    fireEvent.change(screen.getByLabelText("Role, skill, or keyword"), {
      target: { value: "engineer" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Search opportunities/i }));

    expect(
      await screen.findByText("Adzuna API credentials are not configured."),
    ).toBeInTheDocument();
    expect(screen.queryByText("Python Developer")).not.toBeInTheDocument();
  });

  it("keeps assistant answers in session chat history", async () => {
    vi.mocked(api.askCareerAssistant).mockResolvedValue({
      question: "What skills match?",
      answer: "Python and FastAPI are supported by the resume evidence.",
      retrieved_chunks: [],
      source_references: [],
      generation_status: "generated",
    });

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Career assistant/i }));
    fireEvent.change(screen.getByLabelText("Your question"), {
      target: { value: "What skills match?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Ask assistant" }));

    await screen.findAllByText("Python and FastAPI are supported by the resume evidence.");
    expect(screen.getByText("You: What skills match?")).toBeInTheDocument();
  });
});
import { afterEach, describe, expect, it, vi } from "vitest";

import { analyzeMatch, searchJobs, uploadResume } from "./api";

describe("frontend API client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("sends search filters and returns provider jobs", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify([]), { status: 200 }),
    );

    await expect(searchJobs("platform engineer", "London")).resolves.toEqual([]);

    const [url] = fetchMock.mock.calls[0];
    expect(String(url)).toContain("/api/jobs?query=platform+engineer&location=London");
  });

  it("uploads a PDF as multipart form data without setting a content type", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          candidate_id: "candidate-42",
          filename: "resume.pdf",
          uploaded_at: "2026-01-01T00:00:00Z",
          rag_status: "indexed",
          resume: { skills: [] },
          indexed_chunks: 1,
        }),
        { status: 200 },
      ),
    );
    const file = new File(["%PDF-1.7"], "resume.pdf", { type: "application/pdf" });

    await expect(uploadResume(file)).resolves.toMatchObject({
      candidate_id: "candidate-42",
      rag_status: "indexed",
    });

    const [, options] = fetchMock.mock.calls[0];
    expect(options?.body).toBeInstanceOf(FormData);
    expect(options?.headers).toBeUndefined();
  });

  it("keeps the selected model in the analysis request", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          candidate_id: "candidate-42",
          job_id: "job-7",
          selected_model: "logistic_regression",
        }),
        { status: 200 },
      ),
    );

    await analyzeMatch("candidate-42", "job-7", "logistic_regression");

    const [, options] = fetchMock.mock.calls[0];
    expect(JSON.parse(String(options?.body))).toEqual({
      candidate_id: "candidate-42",
      job_id: "job-7",
      model_name: "logistic_regression",
    });
  });
});
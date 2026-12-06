import json
import re
from collections.abc import Mapping
from typing import Any

from app.models.job import Job
from app.models.matching import (
    MatchAnalysisResponse,
    MatchEvidence,
    MatchSourceReference,
    ModelName,
)
from app.models.resume import ResumeData
from app.services.llm_provider import LLMConfigurationError, LLMError
from app.services.llm_service import LLMService
from app.services.ml_matching_service import (
    DEFAULT_MODEL_NAME,
    EXPERIMENTAL_PREDICTION_WARNING,
    MLMatchingService,
)
from app.services.rag_retrieval_service import SemanticRetriever
from app.services.text_preparation_service import (
    prepare_job_text,
    prepare_resume_text,
)
from scripts.feature_engineering.utils import (
    SKILL_ALIASES,
    normalize_skill,
    normalize_skill_set,
)


EXPLANATION_SYSTEM_PROMPT = (
    "You explain an experimental job-match model using only the supplied "
    "retrieved resume and job evidence. Keep the separately supplied ML "
    "prediction unchanged: do not recalculate, override, or reinterpret its "
    "category or probability. Explain that the model score is experimental. "
    "Cite evidence with its chunk_id. Do not invent skills, experience, or "
    "education. Absence from retrieved text is not proof of absence from a "
    "resume; call out incomplete or unavailable evidence. Compare explicit "
    "experience and education requirements where supported, state limitations, "
    "and give concise actionable recommendations."
)
_WORD_BOUNDARY = r"(?<!\w){}(?!\w)"


def _required_skills(job: Job) -> list[str]:
    seen: set[str] = set()
    skills: list[str] = []
    for skill in job.required_skills:
        normalized = normalize_skill(skill)
        if normalized and normalized not in seen:
            seen.add(normalized)
            skills.append(skill.strip())
    return skills


def _skill_is_evidenced(skill: str, evidence_text: str) -> bool:
    normalized = normalize_skill(skill)
    aliases = {normalized}
    aliases.update(
        alias
        for alias, canonical in SKILL_ALIASES.items()
        if canonical == normalized
    )
    return any(
        re.search(
            _WORD_BOUNDARY.format(re.escape(alias)),
            evidence_text,
            flags=re.IGNORECASE,
        )
        is not None
        for alias in aliases
        if alias
    )


def _evidence_record(chunk: Mapping[str, Any], source_type: str) -> MatchEvidence:
    metadata = chunk.get("metadata") or {}
    return MatchEvidence(
        chunk_id=str(chunk["chunk_id"]),
        document_id=chunk.get("document_id"),
        source_type=source_type,
        text=str(chunk.get("chunk_text") or ""),
        similarity=float(chunk.get("similarity", 0.0)),
        title=metadata.get("title"),
    )


def _source_reference(
    evidence: MatchEvidence,
    candidate_id: str,
    job_id: str,
) -> MatchSourceReference:
    return MatchSourceReference(
        chunk_id=evidence.chunk_id,
        document_id=evidence.document_id,
        source_type=evidence.source_type,
        candidate_id=candidate_id if evidence.source_type == "resume" else None,
        job_id=job_id if evidence.source_type == "job" else None,
        title=evidence.title,
    )


def _relevant_chunks(
    chunks: list[dict[str, Any]],
    source_type: str,
    candidate_id: str,
    job_id: str,
) -> list[dict[str, Any]]:
    identifier = "candidate_id" if source_type == "resume" else "job_id"
    expected = candidate_id if source_type == "resume" else job_id
    return [
        chunk
        for chunk in chunks
        if (chunk.get("metadata") or {}).get("source_type") == source_type
        and (chunk.get("metadata") or {}).get(identifier) == expected
        and isinstance(chunk.get("chunk_id"), str)
        and bool(chunk["chunk_id"])
    ]


def build_explanation_context(
    candidate_id: str,
    job_id: str,
    predicted_match: str,
    match_probability: float,
    engineered_features: dict[str, float],
    resume_evidence: list[MatchEvidence],
    job_evidence: list[MatchEvidence],
    matched_skills: list[str],
    missing_required_skills: list[str],
    required_skills: list[str],
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "job_id": job_id,
        "ml_prediction": {
            "category": predicted_match,
            "good_match_probability": match_probability,
            "experimental_warning": EXPERIMENTAL_PREDICTION_WARNING,
        },
        "engineered_features": engineered_features,
        "required_skills": required_skills,
        "matched_skills_supported_by_retrieved_resume_evidence": matched_skills,
        "required_skills_not_found_in_retrieved_or_structured_resume": (
            missing_required_skills
        ),
        "resume_evidence": [
            {
                "chunk_id": evidence.chunk_id,
                "document_id": evidence.document_id,
                "text": evidence.text,
            }
            for evidence in resume_evidence
        ],
        "job_evidence": [
            {
                "chunk_id": evidence.chunk_id,
                "document_id": evidence.document_id,
                "text": evidence.text,
            }
            for evidence in job_evidence
        ],
        "limitations": [
            limitation
            for limitation, is_present in (
                ("resume evidence is unavailable", not resume_evidence),
                ("job-description evidence is unavailable", not job_evidence),
            )
            if is_present
        ]
        + ["retrieved chunks may not represent the complete source documents"],
    }


class MLRAGOrchestrationService:
    def __init__(
        self,
        ml_matching_service: MLMatchingService,
        retriever: SemanticRetriever,
        llm_service: LLMService,
        top_k: int = 5,
    ) -> None:
        self.ml_matching_service = ml_matching_service
        self.retriever = retriever
        self.llm_service = llm_service
        self.top_k = top_k

    async def analyze(
        self,
        candidate_id: str,
        job_id: str,
        resume: ResumeData,
        job: Job,
        model_name: ModelName = DEFAULT_MODEL_NAME,
    ) -> MatchAnalysisResponse:
        if job.job_id != job_id:
            raise ValueError("Resolved job record does not match job_id.")

        prediction = self.ml_matching_service.predict(
            candidate_id=candidate_id,
            resume=resume,
            job=job,
            model_name=model_name,
        )
        resume_text = prepare_resume_text(resume)
        job_text = prepare_job_text(job)

        resume_retrieval = self.retriever.retrieve(
            question=job_text,
            top_k=self.top_k,
            source_type="resume",
            candidate_id=candidate_id,
        )
        job_retrieval = self.retriever.retrieve(
            question=resume_text,
            top_k=self.top_k,
            source_type="job",
            job_id=job_id,
        )

        resume_chunks = _relevant_chunks(
            resume_retrieval.chunks,
            "resume",
            candidate_id,
            job_id,
        )
        job_chunks = _relevant_chunks(
            job_retrieval.chunks,
            "job",
            candidate_id,
            job_id,
        )
        resume_evidence = [
            _evidence_record(chunk, "resume") for chunk in resume_chunks
        ]
        job_evidence = [_evidence_record(chunk, "job") for chunk in job_chunks]
        required_skills = _required_skills(job)
        retrieved_resume_text = "\n".join(
            evidence.text for evidence in resume_evidence
        )
        structured_resume_skills = normalize_skill_set(
            "; ".join(resume.skills)
        )
        if resume_evidence:
            matched_skills = [
                skill
                for skill in required_skills
                if _skill_is_evidenced(skill, retrieved_resume_text)
            ]
            if structured_resume_skills:
                missing_required_skills = [
                    skill
                    for skill in required_skills
                    if normalize_skill(skill) not in structured_resume_skills
                    and not _skill_is_evidenced(skill, retrieved_resume_text)
                ]
            else:
                missing_required_skills = []
        else:
            matched_skills = []
            missing_required_skills = []

        context = build_explanation_context(
            candidate_id=candidate_id,
            job_id=job_id,
            predicted_match=prediction.predicted_match,
            match_probability=prediction.match_probability,
            engineered_features=prediction.engineered_features,
            resume_evidence=resume_evidence,
            job_evidence=job_evidence,
            matched_skills=matched_skills,
            missing_required_skills=missing_required_skills,
            required_skills=required_skills,
        )

        if not resume_evidence and not job_evidence:
            explanation = (
                "Evidence is insufficient: no relevant resume or job-description "
                "chunks were retrieved. The ML prediction is still available, "
                "but no evidence-based skills, experience, or education "
                "explanation can be provided."
            )
            explanation_status = "insufficient_evidence"
        else:
            prompt = (
                "Explain the following job-match analysis. Treat the ML "
                "prediction as fixed; do not change it. Use only retrieved "
                "evidence for factual claims, identify evidence limitations, "
                "and cite chunk IDs. Evidence may be incomplete.\n\n"
                "Analysis context (JSON):\n{}".format(
                    json.dumps(context, ensure_ascii=False, allow_nan=False)
                )
            )
            try:
                generated = await self.llm_service.generate_answer(
                    system_prompt=EXPLANATION_SYSTEM_PROMPT,
                    user_prompt=prompt,
                )
                explanation = generated["answer"]
                explanation_status = "generated"
            except LLMConfigurationError:
                explanation = (
                    "Retrieved evidence is available, but personalized "
                    "explanation generation is unavailable because the LLM "
                    "is not configured. The ML prediction and retrieved "
                    "evidence remain available separately."
                )
                explanation_status = "unavailable"
            except LLMError:
                explanation = (
                    "Retrieved evidence is available, but personalized "
                    "explanation generation failed. The ML prediction and "
                    "retrieved evidence remain available separately."
                )
                explanation_status = "failed"

        source_references = [
            _source_reference(evidence, candidate_id, job_id)
            for evidence in resume_evidence + job_evidence
        ]
        retrieval_metadata = {
            "resume": resume_retrieval.metadata,
            "job": job_retrieval.metadata,
        }
        return MatchAnalysisResponse(
            candidate_id=candidate_id,
            job_id=job_id,
            selected_model=prediction.selected_model,
            predicted_match=prediction.predicted_match,
            match_probability=prediction.match_probability,
            experimental_prediction_warning=EXPERIMENTAL_PREDICTION_WARNING,
            engineered_features=prediction.engineered_features,
            resume_evidence=resume_evidence,
            job_evidence=job_evidence,
            matched_skills=matched_skills,
            missing_required_skills=missing_required_skills,
            explanation=explanation,
            explanation_generation_status=explanation_status,
            source_references=source_references,
            retrieval_metadata=retrieval_metadata,
        )
import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from app.services.document_preparation_service import (
    DocumentPreparationError,
    PreparedDocument,
    clean_document_text,
)


DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50
APPROXIMATE_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_ABBREVIATIONS = re.compile(
    r"\b(?:e\.g|i\.e|mr|mrs|ms|dr|prof|vs|etc|approx|u\.s)\.",
    re.IGNORECASE,
)


class ChunkingError(ValueError):
    pass


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    source_type: Literal["resume", "job"]
    candidate_id: str | None = None
    job_id: str | None = None
    chunk_index: int
    chunk_text: str
    title: str
    metadata: dict[str, Any]
    source: dict[str, Any]

    @model_validator(mode="after")
    def validate_source_identifier(self) -> "DocumentChunk":
        if self.source_type == "resume":
            valid_identifier = bool(self.candidate_id) and self.job_id is None
        else:
            valid_identifier = bool(self.job_id) and self.candidate_id is None
        if not valid_identifier:
            raise ValueError(
                "A chunk must have only the identifier matching its source_type."
            )
        if not self.chunk_text.strip():
            raise ValueError("Chunk text must not be empty.")
        return self


TokenCounter = Callable[[str], int]


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ChunkingError("chunk_size must be a positive integer.")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
    ):
        raise ChunkingError("chunk_overlap must be a non-negative integer.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("chunk_overlap must be smaller than chunk_size.")


def approximate_token_count(text: str) -> int:
    """Count word-like terms and punctuation as a documented token approximation."""
    return len(APPROXIMATE_TOKEN_PATTERN.findall(text))


def _token_count(text: str, token_counter: TokenCounter) -> int:
    count = token_counter(text)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ChunkingError("The token counter must return a non-negative integer.")
    if text.strip() and count == 0:
        raise ChunkingError("The token counter returned zero for non-empty text.")
    return count


def _validate_document(value: PreparedDocument | Mapping[str, Any]) -> PreparedDocument:
    if isinstance(value, PreparedDocument):
        document = value
    elif isinstance(value, Mapping):
        content = value.get("content")
        if isinstance(content, str) and not content.strip():
            raise ChunkingError("Prepared document has empty content.")
        try:
            document = PreparedDocument.model_validate(dict(value))
        except ValidationError as exc:
            fields = ", ".join(
                ".".join(str(part) for part in error["loc"]) or "<root>"
                for error in exc.errors(include_input=False, include_url=False)
            )
            raise ChunkingError(
                "Prepared document is invalid; check fields: {}.".format(
                    fields or "unknown"
                )
            ) from exc
    else:
        raise ChunkingError(
            "Each input document must be a PreparedDocument or mapping."
        )

    try:
        content = clean_document_text(document.content)
    except DocumentPreparationError as exc:
        raise ChunkingError("Prepared document content must be text.") from exc
    if not content:
        raise ChunkingError(
            "Prepared document '{}' has empty content.".format(document.document_id)
        )
    return document.model_copy(update={"content": content})


def _split_sentences(text: str) -> list[str]:
    units = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        protected = _SENTENCE_ABBREVIATIONS.sub(
            lambda match: match.group(0).replace(".", "\ue000"),
            line,
        )
        for sentence in re.split(r"(?<=[.!?])\s+", protected):
            restored = sentence.replace("\ue000", ".").strip()
            if restored:
                units.append(restored)
    return units


def _split_long_word(
    word: str,
    chunk_size: int,
    token_counter: TokenCounter,
) -> list[str]:
    parts = []
    start = 0
    while start < len(word):
        low = start + 1
        high = len(word)
        best_end = start
        while low <= high:
            middle = (low + high) // 2
            if _token_count(word[start:middle], token_counter) <= chunk_size:
                best_end = middle
                low = middle + 1
            else:
                high = middle - 1
        if best_end == start:
            raise ChunkingError(
                "A single character exceeds the configured token chunk size."
            )
        parts.append(word[start:best_end])
        start = best_end
    return parts


def _hard_split_unit(
    text: str,
    chunk_size: int,
    token_counter: TokenCounter,
) -> list[str]:
    parts = []
    current = ""
    for word_match in re.finditer(r"\S+", text):
        word = word_match.group(0)
        if _token_count(word, token_counter) > chunk_size:
            if current:
                parts.append(current)
                current = ""
            parts.extend(_split_long_word(word, chunk_size, token_counter))
            continue

        candidate = "{} {}".format(current, word).strip() if current else word
        if current and _token_count(candidate, token_counter) > chunk_size:
            parts.append(current)
            current = word
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _split_oversized_unit(
    text: str,
    chunk_size: int,
    token_counter: TokenCounter,
) -> list[str]:
    if _token_count(text, token_counter) <= chunk_size:
        return [text]

    parts = []
    current = ""
    for clause in re.split(r"(?<=[,;:])\s+", text):
        candidate = "{} {}".format(current, clause).strip() if current else clause
        if current and _token_count(candidate, token_counter) > chunk_size:
            parts.append(current)
            current = ""
        if _token_count(clause, token_counter) > chunk_size:
            if current:
                parts.append(current)
                current = ""
            parts.extend(_hard_split_unit(clause, chunk_size, token_counter))
        else:
            current = "{} {}".format(current, clause).strip() if current else clause
    if current:
        parts.append(current)
    return parts


def _overlap_suffix(
    units: list[str],
    chunk_size: int,
    chunk_overlap: int,
    token_counter: TokenCounter,
) -> list[str]:
    if not chunk_overlap:
        return []

    suffix = []
    for unit in reversed(units):
        candidate = [unit] + suffix
        joined = " ".join(candidate)
        if _token_count(joined, token_counter) > chunk_size:
            break
        suffix = candidate
        if _token_count(joined, token_counter) >= chunk_overlap:
            break
    return suffix


def _pack_units(
    units: list[str],
    chunk_size: int,
    chunk_overlap: int,
    token_counter: TokenCounter,
) -> list[str]:
    chunks = []
    current: list[str] = []
    for unit in units:
        candidate = " ".join(current + [unit])
        if current and _token_count(candidate, token_counter) > chunk_size:
            chunks.append(" ".join(current))
            current = _overlap_suffix(
                current,
                chunk_size,
                chunk_overlap,
                token_counter,
            )
            while current and _token_count(
                " ".join(current + [unit]), token_counter
            ) > chunk_size:
                current.pop(0)
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _create_chunk_id(document_id: str, index: int, chunk_text: str) -> str:
    identity = "{}\0{}\0{}".format(document_id, index, chunk_text)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return "chunk-{}".format(digest)


def chunk_document(
    document: PreparedDocument | Mapping[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    token_counter: TokenCounter = approximate_token_count,
) -> list[DocumentChunk]:
    validate_chunk_settings(chunk_size, chunk_overlap)
    prepared = _validate_document(document)
    units = []
    for sentence in _split_sentences(prepared.content):
        units.extend(
            _split_oversized_unit(sentence, chunk_size, token_counter)
        )
    chunk_texts = _pack_units(units, chunk_size, chunk_overlap, token_counter)

    chunks = []
    for index, chunk_text in enumerate(chunk_texts):
        chunks.append(
            DocumentChunk(
                chunk_id=_create_chunk_id(prepared.document_id, index, chunk_text),
                document_id=prepared.document_id,
                source_type=prepared.source_type,
                candidate_id=prepared.candidate_id,
                job_id=prepared.job_id,
                chunk_index=index,
                chunk_text=chunk_text,
                title=prepared.title,
                metadata=prepared.metadata,
                source=prepared.source,
            )
        )
    return chunks


def chunk_documents(
    documents: Iterable[PreparedDocument | Mapping[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    token_counter: TokenCounter = approximate_token_count,
) -> list[DocumentChunk]:
    validate_chunk_settings(chunk_size, chunk_overlap)
    chunks = []
    seen_document_ids = set()
    seen_chunk_ids = set()
    for document in documents:
        prepared = _validate_document(document)
        if prepared.document_id in seen_document_ids:
            raise ChunkingError(
                "Duplicate prepared document_id '{}'.".format(
                    prepared.document_id
                )
            )
        seen_document_ids.add(prepared.document_id)

        document_chunks = chunk_document(
            prepared,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            token_counter=token_counter,
        )
        for chunk in document_chunks:
            if chunk.chunk_id in seen_chunk_ids:
                raise ChunkingError(
                    "Duplicate chunk_id '{}' was generated.".format(chunk.chunk_id)
                )
            seen_chunk_ids.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks

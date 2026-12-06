import argparse
import json
from pathlib import Path
from typing import Any

from app.services.document_preparation_service import (
    DocumentPreparationError,
    prepare_documents,
    write_prepared_documents,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "rag" / "prepared_documents.json"


def _load_input(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DocumentPreparationError(
            "Could not read input file '{}': {}".format(path, exc)
        ) from exc
    except json.JSONDecodeError as exc:
        raise DocumentPreparationError(
            "Input file '{}' is not valid JSON: {}".format(path, exc)
        ) from exc

    if not isinstance(payload, dict):
        raise DocumentPreparationError(
            "Input JSON must be an object with 'resumes' and/or 'jobs' arrays."
        )

    for key in ("resumes", "jobs"):
        value = payload.get(key, [])
        if not isinstance(value, list):
            raise DocumentPreparationError(
                "Input field '{}' must be an array.".format(key)
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare structured resume and job records for downstream RAG use. "
            "This command does not extract PDFs or fetch jobs."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="JSON file containing structured resume and/or job records.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON array path (default: data/rag/prepared_documents.json).",
    )
    args = parser.parse_args()

    try:
        payload = _load_input(args.input)
        documents = prepare_documents(
            resumes=payload.get("resumes", []),
            jobs=payload.get("jobs", []),
        )
        output_path = write_prepared_documents(documents, args.output)
    except DocumentPreparationError as exc:
        parser.error(str(exc))

    print(
        "Prepared {} document(s) at {}.".format(
            len(documents),
            output_path,
        )
    )


if __name__ == "__main__":
    main()

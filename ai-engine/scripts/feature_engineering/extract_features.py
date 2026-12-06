import argparse
from pathlib import Path
from typing import Any

from scripts.dataset.common import read_dataset
from scripts.feature_engineering.utils import (
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_FEATURES_PATH,
    DEFAULT_INPUT_PATH,
    FeatureEngineeringError,
    build_input_features,
    build_record_ids,
    load_embeddings,
    normalize_embedding_text,
    write_feature_csv,
)


def extract_features(
    input_path: Path = DEFAULT_INPUT_PATH,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    output_path: Path = DEFAULT_FEATURES_PATH,
) -> list[dict[str, Any]]:
    rows = read_dataset(input_path)
    record_ids = build_record_ids(rows)
    resume_embeddings, job_embeddings = load_embeddings(
        embeddings_dir,
        record_ids,
        [normalize_embedding_text(row.get("resume_text", "")) for row in rows],
        [normalize_embedding_text(row.get("job_description", "")) for row in rows],
    )
    feature_rows = []
    for index, (row, record_id) in enumerate(zip(rows, record_ids)):
        label = row.get("matching_label", "")
        if label not in {"0", "1"}:
            raise FeatureEngineeringError(
                "Record {} has invalid matching_label {!r}; expected 0 or 1.".format(
                    record_id, label
                )
            )
        features = build_input_features(
            row,
            record_id,
            resume_embeddings[index],
            job_embeddings[index],
        )
        feature_rows.append(
            {
                "record_id": record_id,
                **features,
                "matching_label": label,
            }
        )
    write_feature_csv(output_path, feature_rows)
    return feature_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the numerical resume/job feature CSV without training a model."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_FEATURES_PATH)
    args = parser.parse_args()

    rows = extract_features(args.input, args.embeddings_dir, args.output)
    print("Wrote {} records to {}".format(len(rows), args.output))
    print("Input features: semantic and structured numeric features only.")
    print("matching_label was copied as the target and was not used to compute features.")


if __name__ == "__main__":
    main()

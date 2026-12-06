import argparse
from pathlib import Path

from scripts.dataset.common import (
    DEFAULT_DATASET_PATH,
    clean_row,
    duplicate_summary,
    missing_value_summary,
    read_dataset,
    write_dataset,
)


def preprocess_dataset(input_path: Path, output_path: Path) -> dict[str, object]:
    rows = read_dataset(input_path)
    cleaned_rows = [clean_row(row) for row in rows]
    write_dataset(output_path, cleaned_rows)
    return {
        "records_written": len(cleaned_rows),
        "missing_values": missing_value_summary(cleaned_rows),
        "duplicates": duplicate_summary(cleaned_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean text fields and report missing values and duplicates."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Input CSV (default: ai-engine/data/ml/resume_job_matches.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Cleaned CSV output (defaults to overwriting the input dataset)",
    )
    args = parser.parse_args()
    result = preprocess_dataset(args.input, args.output)
    print("Preprocessed {} records to {}".format(result["records_written"], args.output))
    print("Missing values: {}".format(result["missing_values"]["total_missing_values"]))
    print("Duplicate records: {}".format(result["duplicates"]["exact_duplicate_records"]))
    print(
        "Duplicate candidate/job pairs: {}".format(
            result["duplicates"]["duplicate_candidate_job_pairs"]
        )
    )


if __name__ == "__main__":
    main()

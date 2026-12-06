import argparse
from pathlib import Path

from scripts.dataset.common import DEFAULT_DATASET_PATH, write_dataset


SYNTHETIC_RECORDS = [
    {
        "candidate_id": "synthetic-candidate-001",
        "job_id": "synthetic-job-001",
        "resume_text": (
            "Backend developer with 3 years of experience building Python APIs "
            "and services. Skills include Python, FastAPI, SQL, and Docker. "
            "Bachelor's degree in Computer Science."
        ),
        "job_description": (
            "Build and maintain backend APIs. Requires Python, FastAPI, and SQL, "
            "at least 2 years of experience, and a bachelor's degree in Computer "
            "Science or a related field."
        ),
        "candidate_skills": "Python; FastAPI; SQL; Docker",
        "required_skills": "Python; FastAPI; SQL",
        "experience": "3",
        "required_experience": "2",
        "education": "Bachelor's degree in Computer Science",
        "job_title": "Backend Python Developer",
        "matching_label": "1",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-002",
        "job_id": "synthetic-job-002",
        "resume_text": (
            "Frontend developer with 2 years of experience creating responsive "
            "web applications. Skills include React, JavaScript, CSS, and HTML. "
            "Bachelor's degree in Information Systems."
        ),
        "job_description": (
            "Develop user-facing web features with React and JavaScript. Requires "
            "CSS, at least 1 year of experience, and a bachelor's degree or equivalent."
        ),
        "candidate_skills": "React; JavaScript; CSS; HTML",
        "required_skills": "React; JavaScript; CSS",
        "experience": "2",
        "required_experience": "1",
        "education": "Bachelor's degree in Information Systems",
        "job_title": "Frontend Developer",
        "matching_label": "1",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-003",
        "job_id": "synthetic-job-003",
        "resume_text": (
            "Junior data analyst with 1 year of experience. Skills include SQL, "
            "Python, Excel, and dashboard reporting. Bachelor's degree in Statistics."
        ),
        "job_description": (
            "Analyze business data using SQL, Python, Excel, and Tableau. Requires "
            "3 years of experience and a bachelor's degree or equivalent."
        ),
        "candidate_skills": "SQL; Python; Excel",
        "required_skills": "SQL; Python; Excel; Tableau",
        "experience": "1",
        "required_experience": "3",
        "education": "Bachelor's degree in Statistics",
        "job_title": "Data Analyst",
        "matching_label": "0",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-004",
        "job_id": "synthetic-job-004",
        "resume_text": (
            "Entry-level developer with 1 year of experience. Skills include "
            "Python and SQL. Associate degree in Information Technology."
        ),
        "job_description": (
            "Own senior backend services using Python, FastAPI, Docker, and SQL. "
            "Requires 5 years of experience and a bachelor's degree or equivalent."
        ),
        "candidate_skills": "Python; SQL",
        "required_skills": "Python; FastAPI; Docker; SQL",
        "experience": "1",
        "required_experience": "5",
        "education": "Associate degree in Information Technology",
        "job_title": "Senior Backend Engineer",
        "matching_label": "0",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-005",
        "job_id": "synthetic-job-005",
        "resume_text": (
            "Java backend engineer with 6 years of experience. Skills include "
            "Java, Spring Boot, Maven, and REST APIs. Bachelor's degree in Computer Science."
        ),
        "job_description": (
            "Build Java services with Spring Boot and Maven. Requires 5 years of "
            "experience and a bachelor's degree or related qualification."
        ),
        "candidate_skills": "Java; Spring Boot; Maven; REST APIs",
        "required_skills": "Java; Spring Boot; Maven",
        "experience": "6",
        "required_experience": "5",
        "education": "Bachelor's degree in Computer Science",
        "job_title": "Java Backend Engineer",
        "matching_label": "1",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-006",
        "job_id": "synthetic-job-006",
        "resume_text": (
            "QA automation engineer with 3 years of experience. Skills include "
            "Python, Selenium, Pytest, and CI/CD. Bachelor's degree in Information Technology."
        ),
        "job_description": (
            "Create automated tests using Python, Selenium, and Pytest. Requires "
            "2 years of experience and a bachelor's degree or equivalent."
        ),
        "candidate_skills": "Python; Selenium; Pytest; CI/CD",
        "required_skills": "Python; Selenium; Pytest",
        "experience": "3",
        "required_experience": "2",
        "education": "Bachelor's degree in Information Technology",
        "job_title": "QA Automation Engineer",
        "matching_label": "1",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-007",
        "job_id": "synthetic-job-007",
        "resume_text": (
            "Product designer with 5 years of experience. Skills include Figma, "
            "UX research, and prototyping. Diploma in Graphic Design."
        ),
        "job_description": (
            "Lead product design using Figma, UX research, and prototyping. Requires "
            "2 years of experience and a bachelor's degree in design or a related field."
        ),
        "candidate_skills": "Figma; UX research; prototyping",
        "required_skills": "Figma; UX research; prototyping",
        "experience": "5",
        "required_experience": "2",
        "education": "Diploma in Graphic Design",
        "job_title": "Product Designer",
        "matching_label": "0",
        "is_synthetic": "true",
    },
    {
        "candidate_id": "synthetic-candidate-008",
        "job_id": "synthetic-job-008",
        "resume_text": (
            "Machine learning engineer with 4 years of experience. Skills include "
            "Python, PyTorch, scikit-learn, and SQL. Master's degree in Data Science."
        ),
        "job_description": (
            "Develop machine learning systems with Python, PyTorch, and scikit-learn. "
            "Requires 3 years of experience and a master's degree in Data Science."
        ),
        "candidate_skills": "Python; PyTorch; scikit-learn; SQL",
        "required_skills": "Python; PyTorch; scikit-learn",
        "experience": "4",
        "required_experience": "3",
        "education": "Master's degree in Data Science",
        "job_title": "Machine Learning Engineer",
        "matching_label": "1",
        "is_synthetic": "true",
    },
]


def create_dataset(output_path: Path = DEFAULT_DATASET_PATH) -> int:
    write_dataset(output_path, SYNTHETIC_RECORDS)
    return len(SYNTHETIC_RECORDS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the deterministic synthetic SmartApply matching dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="CSV output path (default: ai-engine/data/ml/resume_job_matches.csv)",
    )
    args = parser.parse_args()
    count = create_dataset(args.output)
    print("Wrote {} synthetic records to {}".format(count, args.output))


if __name__ == "__main__":
    main()

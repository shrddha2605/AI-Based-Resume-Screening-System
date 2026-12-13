
from modules.semantic_matcher import compare_resume_to_job
from modules.nlp_processor import normalize_skill_list
from modules.resume_parser import extract_skills

import re


def flatten_skills(skills):
    """Convert categorized skills into a flat list."""

    if isinstance(skills, dict):
        return [
            skill
            for category_skills in skills.values()
            for skill in category_skills
        ]

    return skills or []


def calculate_skill_coverage(resume_skills, job_skills):
    """Calculate required skill coverage."""

    required = set(normalize_skill_list(job_skills))
    available = set(normalize_skill_list(resume_skills))

    if not required:
        return 0.0, [], []

    matched = sorted(required.intersection(available))
    missing = sorted(required.difference(available))

    coverage = (len(matched) / len(required)) * 100

    return round(coverage, 2), matched, missing


def extract_years_of_experience(text):
    """Extract explicitly mentioned experience duration."""

    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*years?\s+of\s+experience",
        r"experience\s+of\s+(\d+(?:\.\d+)?)\+?\s*years?"
    ]

    values = []

    for pattern in patterns:
        matches = re.findall(pattern, text.lower())

        for value in matches:
            values.append(float(value))

    return max(values, default=0.0)


def calculate_experience_score(candidate_years, required_years):
    """Calculate experience requirement coverage."""

    if required_years <= 0:
        return None

    score = min(candidate_years / required_years, 1.0) * 100

    return round(score, 2)


def calculate_final_score(
    skill_score,
    text_match_score,
    experience_score=None
):
    """Calculate final weighted matching score."""

    if experience_score is None:

        final_score = (
            0.50 * skill_score +
            0.50 * text_match_score
        )

    else:

        final_score = (
            0.40 * skill_score +
            0.40 * text_match_score +
            0.20 * experience_score
        )

    return round(final_score, 2)


def rank_candidates(
    candidates,
    job_description,
    required_years=0
):
    """Analyze and rank multiple candidates."""

    job_skill_data = extract_skills(job_description)
    job_skills = flatten_skills(job_skill_data)

    results = []

    for candidate in candidates:

        resume_text = candidate.get("raw_text", "")

        resume_skills = flatten_skills(
            candidate.get(
                "total_skills",
                candidate.get("skills", [])
            )
        )

        coverage, matched, missing = calculate_skill_coverage(
            resume_skills,
            job_skills
        )

        similarity = compare_resume_to_job(
            resume_text,
            job_description,
            use_semantic=True
        )

        candidate_years = extract_years_of_experience(
            resume_text
        )

        experience_score = calculate_experience_score(
            candidate_years,
            required_years
        )

        final_score = calculate_final_score(
            coverage,
            similarity["matching_score"],
            experience_score
        )

        results.append({
            "candidate_name": candidate.get("name", "Unknown"),
            "email": candidate.get("email", "Not Found"),
            "skill_coverage": coverage,
            "tfidf_similarity": similarity["tfidf_similarity"],
            "semantic_similarity": similarity["semantic_similarity"],
            "text_match_score": similarity["matching_score"],
            "experience_years": candidate_years,
            "experience_score": experience_score,
            "matched_skills": matched,
            "missing_skills": missing,
            "final_score": final_score
        })

    results.sort(
        key=lambda item: item["final_score"],
        reverse=True
    )

    for position, candidate in enumerate(results, start=1):
        candidate["rank"] = position

    return results

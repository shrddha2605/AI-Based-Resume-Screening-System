
import re
from collections import Counter


# Standardize different names for the same skill
SKILL_NORMALIZATION = {
    "ml": "machine learning",
    "machine-learning": "machine learning",
    "dl": "deep learning",
    "natural language processing": "nlp",
    "gen ai": "generative ai",
    "genai": "generative ai",
    "amazon web services": "aws",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "js": "javascript",
    "react.js": "react",
    "postgres": "postgresql",
    "cpp": "c++",
}


def normalize_text(text):
    """
    Convert text into a consistent format.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("\n", " ")

    # Remove unnecessary special characters
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_skill(skill):
    """
    Convert skill variations into standard names.
    """

    normalized = normalize_text(skill)

    normalized = normalized.strip(" .")

    return SKILL_NORMALIZATION.get(
        normalized,
        normalized
    )


def normalize_skill_list(skills):
    """
    Normalize a list of extracted skills.
    """

    normalized_skills = []

    for skill in skills:

        standard_skill = normalize_skill(skill)

        if standard_skill:
            normalized_skills.append(standard_skill)

    return sorted(set(normalized_skills))


def tokenize_text(text):
    """
    Split text into individual tokens.
    """

    cleaned_text = normalize_text(text)

    tokens = re.findall(
        r"[a-z0-9]+(?:[+#.-][a-z0-9]+)*",
        cleaned_text
    )

    return tokens


def calculate_keyword_frequency(text):
    """
    Calculate word frequency in resume text.
    """

    tokens = tokenize_text(text)

    return Counter(tokens)


def extract_skill_context(text, skill, window=8):
    """
    Find text surrounding a particular skill.
    """

    normalized_text = normalize_text(text)
    normalized_skill = normalize_skill(skill)

    pattern = re.escape(normalized_skill)

    matches = list(
        re.finditer(pattern, normalized_text)
    )

    contexts = []

    for match in matches:

        start = max(0, match.start() - 100)
        end = min(
            len(normalized_text),
            match.end() + 100
        )

        contexts.append(
            normalized_text[start:end]
        )

    return contexts


def process_resume_text(text, extracted_skills):
    """
    Main NLP processing pipeline.
    """

    cleaned_text = normalize_text(text)

    normalized_skills = normalize_skill_list(
        extracted_skills
    )

    word_frequency = calculate_keyword_frequency(
        cleaned_text
    )

    return {
        "cleaned_text": cleaned_text,
        "tokens": tokenize_text(cleaned_text),
        "normalized_skills": normalized_skills,
        "keyword_frequency": dict(word_frequency),
        "word_count": len(cleaned_text.split())
    }

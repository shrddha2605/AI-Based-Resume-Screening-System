
import re
import io
from pypdf import PdfReader


# Technical skills database
SKILLS_DATABASE = {
    "Programming": [
        "Python", "Java", "C++", "C", "JavaScript"
    ],
    "Data Science": [
        "Machine Learning", "Deep Learning",
        "Natural Language Processing", "NLP",
        "Pandas", "NumPy", "Scikit-learn"
    ],
    "Cloud": [
        "AWS", "Azure", "Google Cloud", "Docker"
    ],
    "Database": [
        "SQL", "MySQL", "PostgreSQL", "MongoDB"
    ],
    "AI": [
        "Generative AI", "GenAI", "LLM",
        "TensorFlow", "PyTorch"
    ],
    "Web Development": [
        "HTML", "CSS", "React", "Flask", "Django"
    ]
}


def extract_text_from_pdf(pdf_file):
    """Extract readable text from an uploaded PDF."""

    try:
        pdf_bytes = pdf_file.getvalue()
        reader = PdfReader(io.BytesIO(pdf_bytes))

        extracted_text = []

        for page in reader.pages:
            text = page.extract_text() or ""
            extracted_text.append(text)

        return "\n".join(extracted_text)

    except Exception as error:
        raise ValueError(
            f"PDF extraction failed: {error}"
        )


def clean_text(text):
    """Normalize extracted resume text."""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_email(text):
    """Identify email address."""

    match = re.search(
        r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        text
    )

    return match.group(0) if match else "Not Found"


def extract_phone(text):
    """Identify a phone number."""

    match = re.search(
        r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)",
        text
    )

    return match.group(0) if match else "Not Found"


def extract_name(text):
    """Heuristic name extraction from the first lines."""

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines[:8]:

        if "@" in line or any(char.isdigit() for char in line):
            continue

        if len(line.split()) in range(2, 5):
            if re.fullmatch(r"[A-Za-z .'-]+", line):
                return line.strip()

    return "Not Found"


def extract_skills(text):
    """Identify technical skills from resume."""

    normalized_text = clean_text(text)
    extracted_skills = {}

    for category, skills in SKILLS_DATABASE.items():

        matched = []

        for skill in skills:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(skill.lower())
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, normalized_text):
                matched.append(skill)

        if matched:
            extracted_skills[category] = sorted(set(matched))

    return extracted_skills


def extract_education(text):
    """Find education-related resume lines."""

    education_keywords = [
        "b.tech", "bachelor", "master",
        "m.tech", "mca", "bca",
        "degree", "university", "college",
        "ssc", "hsc", "diploma"
    ]

    education = []

    for line in text.splitlines():

        if any(
            keyword in line.lower()
            for keyword in education_keywords
        ):
            education.append(line.strip())

    return education


def extract_experience(text):
    """Find experience-related lines."""

    keywords = [
        "experience", "internship",
        "worked at", "work experience",
        "years of experience"
    ]

    experience = []

    for line in text.splitlines():

        if any(
            keyword in line.lower()
            for keyword in keywords
        ):
            experience.append(line.strip())

    return experience


def extract_projects(text):
    """Find project-related lines."""

    projects = []
    capture = False

    for line in text.splitlines():

        clean_line = line.strip()

        if not clean_line:
            continue

        if "project" in clean_line.lower():
            capture = True
            projects.append(clean_line)
            continue

        if capture:
            if len(projects) >= 10:
                break

            projects.append(clean_line)

    return projects[:10]


def parse_resume(pdf_file):
    """Main resume parsing function."""

    raw_text = extract_text_from_pdf(pdf_file)

    if not raw_text.strip():
        raise ValueError(
            "No readable text found. This PDF may be scanned."
        )

    skills = extract_skills(raw_text)

    total_skills = [
        skill
        for category in skills.values()
        for skill in category
    ]

    candidate = {
        "name": extract_name(raw_text),
        "email": extract_email(raw_text),
        "phone": extract_phone(raw_text),
        "skills": skills,
        "total_skills": sorted(set(total_skills)),
        "education": extract_education(raw_text),
        "experience": extract_experience(raw_text),
        "projects": extract_projects(raw_text),
        "raw_text": raw_text
    }

    return candidate

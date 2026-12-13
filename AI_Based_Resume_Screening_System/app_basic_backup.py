import re
import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Screening System", page_icon="📄", layout="wide")

SKILL_ALIASES = {
    "python": ["python"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "sql": ["sql", "mysql", "postgresql", "postgres"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "natural language processing": ["natural language processing", "nlp"],
    "generative ai": ["generative ai", "gen ai", "genai"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud platform"],
    "html": ["html"],
    "css": ["css"],
    "javascript": ["javascript", "js"],
    "react": ["react", "react.js"],
    "flask": ["flask"],
    "django": ["django"],
    "streamlit": ["streamlit"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "opencv": ["opencv", "open cv"],
    "git": ["git", "github"],
    "docker": ["docker"],
    "linux": ["linux"],
    "data analysis": ["data analysis", "data analytics"],
    "power bi": ["power bi"],
    "excel": ["excel", "ms excel"],
    "communication": ["communication"],
    "problem solving": ["problem solving", "problem-solving"],
}

def extract_pdf_text(uploaded_file):
    """Read text from a PDF uploaded through Streamlit."""
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()

def clean_text(text):
    """Basic NLP preprocessing: lowercase and remove noisy punctuation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_skills(text):
    """Find known skills using whole-word / phrase matching."""
    normalized = clean_text(text)
    found = []
    for canonical, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
            if re.search(pattern, normalized):
                found.append(canonical)
                break
    return sorted(set(found))

def calculate_match(resume_text, job_text, resume_skills, job_skills):
    """Combine document similarity and required-skill coverage transparently."""
    documents = [clean_text(resume_text), clean_text(job_text)]
    if not any(documents):
        return 0.0, 0.0, 0.0

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform(documents)
        similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100
    except ValueError:
        similarity = 0.0

    if job_skills:
        coverage = len(set(resume_skills) & set(job_skills)) / len(set(job_skills)) * 100
    else:
        coverage = 0.0

    # The final score is a prototype indicator, not a hiring decision.
    final_score = (0.5 * similarity) + (0.5 * coverage)
    return round(final_score, 1), round(similarity, 1), round(coverage, 1)

st.title("📄 AI-Based Resume Screening System")
st.caption("An NLP and machine-learning-assisted prototype for comparing resumes with job descriptions.")

with st.sidebar:
    st.header("About this project")
    st.write("Upload one or more PDF resumes, enter a job description, and compare candidate profiles.")
    st.info("The score is an automated screening indicator. Recruiters should review the original resume and make the final decision.")

st.subheader("1. Enter the job description")
job_description = st.text_area(
    "Paste the job description and required skills",
    placeholder="Example: We are looking for a Python Developer with Python, SQL, Machine Learning, NLP and AWS skills...",
    height=160
)

st.subheader("2. Upload candidate resumes")
uploaded_files = st.file_uploader(
    "Upload PDF resumes (you can select multiple files)",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Analyze Resumes", type="primary", use_container_width=True):
    if not job_description.strip():
        st.error("Please enter a job description before analyzing.")
    elif not uploaded_files:
        st.error("Please upload at least one PDF resume.")
    else:
        job_skills = extract_skills(job_description)
        results = []
        detailed_results = []

        with st.spinner("Extracting resume text and calculating matching scores..."):
            for file in uploaded_files:
                try:
                    resume_text = extract_pdf_text(file)
                    if not resume_text:
                        st.warning(f"Could not extract selectable text from {file.name}. It may be a scanned/image-only PDF.")
                        continue

                    resume_skills = extract_skills(resume_text)
                    score, similarity, coverage = calculate_match(
                        resume_text, job_description, resume_skills, job_skills
                    )
                    matched = sorted(set(resume_skills) & set(job_skills))
                    missing = sorted(set(job_skills) - set(resume_skills))

                    results.append({
                        "Candidate / File": file.name,
                        "Overall Match (%)": score,
                        "Text Similarity (%)": similarity,
                        "Required Skill Coverage (%)": coverage,
                        "Matched Skills": ", ".join(matched) if matched else "None detected",
                        "Missing Skills": ", ".join(missing) if missing else "None detected",
                    })
                    detailed_results.append({
                        "filename": file.name,
                        "text": resume_text,
                        "skills": resume_skills,
                        "matched": matched,
                        "missing": missing,
                        "score": score,
                        "similarity": similarity,
                        "coverage": coverage,
                    })
                except Exception as exc:
                    st.error(f"Could not process {file.name}: {exc}")

        if results:
            df = pd.DataFrame(results).sort_values("Overall Match (%)", ascending=False).reset_index(drop=True)
            st.subheader("3. Candidate screening results")
            c1, c2, c3 = st.columns(3)
            c1.metric("Resumes analyzed", len(df))
            c2.metric("Required job skills", len(job_skills))
            c3.metric("Top match", f"{df.iloc[0]['Overall Match (%)']}%")

            st.dataframe(df, use_container_width=True, hide_index=True)

            st.subheader("4. Candidate match visualization")
            chart_data = df[["Candidate / File", "Overall Match (%)"]].set_index("Candidate / File")
            st.bar_chart(chart_data)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download screening report (CSV)",
                data=csv,
                file_name="resume_screening_report.csv",
                mime="text/csv"
            )

            st.subheader("5. Skill analysis by candidate")
            for item in detailed_results:
                with st.expander(f"{item['filename']} — {item['score']}% match"):
                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Matched required skills**")
                        if item["matched"]:
                            st.success(", ".join(item["matched"]))
                        else:
                            st.write("No listed job skills detected.")
                    with right:
                        st.markdown("**Missing required skills**")
                        if item["missing"]:
                            st.warning(", ".join(item["missing"]))
                        else:
                            st.success("All listed job skills detected.")
                    st.write(f"Text similarity: **{item['similarity']}%**")
                    st.write(f"Required-skill coverage: **{item['coverage']}%**")
                    st.markdown("**Skills detected in resume**")
                    st.write(", ".join(item["skills"]) if item["skills"] else "No supported skills detected.")
        else:
            st.warning("No readable resumes were analyzed. Please try text-based PDFs rather than scanned images.")

st.divider()
st.caption("Prototype note: Skill extraction uses a configurable skill dictionary. TF-IDF and cosine similarity measure text similarity; the combined score is not a validated prediction of job performance.")

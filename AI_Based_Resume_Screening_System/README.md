# AI-Based Resume Screening System

An intelligent, NLP-powered resume screening application that helps recruiters compare candidate resumes with job descriptions, analyze skill coverage, and rank candidates based on relevant job requirements.

## Project Overview

The **AI-Based Resume Screening System** is a recruiter-support application built using Python and Streamlit. It analyzes multiple PDF resumes against a given job description and generates candidate rankings using Natural Language Processing (NLP), machine learning techniques, and semantic similarity.

The system also provides a recruiter dashboard, screening history, locally stored resumes, and downloadable screening reports.

## Key Features

- **Multiple Resume Upload:** Upload multiple PDF resumes for screening.
- **Resume Parsing:** Extract candidate information and text from PDF resumes.
- **Skill Extraction:** Identify relevant technical skills from resumes.
- **Semantic Matching:** Compare resumes with job descriptions using Sentence Transformers.
- **Candidate Ranking:** Rank candidates using skill coverage, text similarity, and optional experience coverage.
- **Recruiter Dashboard:** View screening sessions, candidate counts, and stored resumes.
- **Screening History:** Access previous screening results.
- **Candidate Explanation:** Generate candidate explanations using optional OpenAI API integration or a clearly labelled local rule-based fallback.
- **CSV Report:** Download candidate screening results.
- **Local Storage:** Store uploaded PDF resumes and screening history locally using SQLite.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| NLP | Natural Language Processing |
| Text Similarity | TF-IDF, Cosine Similarity |
| Semantic Matching | Sentence Transformers |
| PDF Processing | PyPDF |
| Database | SQLite |
| Data Processing | Pandas |
| Optional AI Integration | OpenAI Responses API |

## How It Works

1. The recruiter enters the job title and job description.
2. Multiple candidate resumes are uploaded in PDF format.
3. The system extracts text and candidate information from the resumes.
4. NLP preprocessing and skill extraction are performed.
5. TF-IDF and semantic similarity techniques compare resumes with the job description.
6. A weighted ranking engine calculates candidate matching scores.
7. Candidates are displayed in ranked order with matched and missing skills.
8. Results can be saved, reviewed, and downloaded as CSV reports.

## Project Structure

```text
AI-Based-Resume-Screening-System/
│
├── modules/
│   ├── resume_parser.py
│   ├── nlp_processor.py
│   ├── semantic_matcher.py
│   ├── ranking_engine.py
│   ├── genai_explainer.py
│   ├── database.py
│   └── local_storage.py
│
├── app.py
├── app_upgraded.py
├── app_basic_backup.py
├── requirements.txt
├── README.md
├── sample_job_description.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shrddha2605/AI-Based-Resume-Screening-System.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Based-Resume-Screening-System/AI_Based_Resume_Screening_System
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app_upgraded.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

## Application Modules

- **resume_parser.py:** Extracts text and candidate details from PDF resumes.
- **nlp_processor.py:** Handles NLP preprocessing and skill normalization.
- **semantic_matcher.py:** Performs text and semantic similarity matching.
- **ranking_engine.py:** Calculates candidate matching scores and rankings.
- **genai_explainer.py:** Generates candidate explanations using optional AI integration or a rule-based fallback.
- **database.py:** Manages screening sessions and candidate result history using SQLite.
- **local_storage.py:** Handles local PDF resume storage.

## Important Note

This project is a recruiter-support prototype. Matching scores are indicators of resume relevance and should not be treated as predictions of job performance or automatic hiring decisions.

Recruiters should manually verify extracted information, review original resumes, and make fair, job-related decisions.

## Future Scope

- Improve resume parsing for scanned PDF documents.
- Add support for additional resume formats.
- Enhance skill extraction and job-role matching.
- Add recruiter authentication and role-based access.
- Develop advanced analytics and reporting features.
- Deploy the application on a cloud platform.

## Author

**Shrddha Kokare**

B.Tech – Computer Science and Business Systems

Project: AI-Based Resume Screening System

---

## Suggested test
Job description:
"We need a Python developer with Python, SQL, machine learning, NLP and AWS skills. Experience with pandas, scikit-learn and data analysis is preferred."

Test with text-based PDF resumes that contain different subsets of these skills.

# AI-Based Resume Screening System

## Overview
A Streamlit prototype that accepts PDF resumes and a job description, extracts resume text, detects technical skills, and ranks candidates using a transparent matching indicator.

## Features
- Upload multiple PDF resumes.
- Extract selectable text from PDF files.
- Detect skills using a configurable NLP-style phrase/alias dictionary.
- Compare resume text with a job description using TF-IDF and cosine similarity.
- Calculate required-skill coverage.
- Combine text similarity and skill coverage into an overall matching indicator.
- Display matched/missing skills and rank candidates.
- Download the screening report as CSV.

## Tech stack
Python, Streamlit, NLP text preprocessing, scikit-learn (TF-IDF + cosine similarity), Pandas, pypdf.

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Open this project folder in VS Code.
3. Open Terminal and create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate it:

   ```bash
   venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Run the application:

   ```bash
   streamlit run app.py
   ```

7. Streamlit opens the application in your browser (usually at `http://localhost:8501`).

## How the score works
- **Text similarity (50%)**: TF-IDF converts the resume and job description into weighted word/phrase vectors. Cosine similarity measures how close those vectors are.
- **Required-skill coverage (50%)**: number of required skills detected in the resume divided by the number of skills detected in the job description.
- **Overall match indicator**: `0.5 × text similarity + 0.5 × skill coverage`.

This is a prototype screening aid, not a validated hiring model. It can miss synonyms or skills not included in the dictionary. Scanned/image-only PDFs need OCR, which is not included in this first version. Recruiters must review candidates fairly and make final decisions themselves.

## Suggested test
Job description:
"We need a Python developer with Python, SQL, machine learning, NLP and AWS skills. Experience with pandas, scikit-learn and data analysis is preferred."

Test with text-based PDF resumes that contain different subsets of these skills.

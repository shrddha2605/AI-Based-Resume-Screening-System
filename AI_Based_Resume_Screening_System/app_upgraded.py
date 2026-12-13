import io
import os
import pandas as pd
import streamlit as st

from modules.resume_parser import parse_resume
from modules.ranking_engine import rank_candidates
from modules.local_storage import (
    initialize_storage,
    save_uploaded_resume,
    get_saved_resumes,
    delete_saved_resume,
)
from modules.database import (
    create_database,
    save_screening_results,
    get_screening_history,
    get_session_results,
    delete_screening_session,
)
from modules.genai_explainer import generate_candidate_explanation


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Screening | Recruiter Workspace",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    .main-title {font-size: 2rem; font-weight: 750; margin-bottom: 0.15rem;}
    .subtle {color: #8b949e; font-size: 0.92rem;}
    .status-card {
        padding: 0.9rem 1rem;
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 12px;
        margin-bottom: .5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# INITIALIZE PROJECT SERVICES
# ---------------------------------------------------------
initialize_storage()
create_database()

st.session_state.setdefault("latest_results", [])
st.session_state.setdefault("latest_session_id", None)
st.session_state.setdefault("latest_job_title", "")
st.session_state.setdefault("latest_job_description", "")
st.session_state.setdefault("latest_explanations", {})


def show_header():
    st.markdown(
        '<div class="main-title">📄 AI-Based Resume Screening System</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Recruiter workspace | NLP • Machine Learning • Sentence Transformers • SQLite"
    )


def results_to_dataframe(results):
    rows = []
    for item in results:
        rows.append(
            {
                "Rank": item.get("rank"),
                "Candidate": item.get("candidate_name", "Unknown"),
                "Email": item.get("email", "Not Found"),
                "Final Match (%)": item.get("final_score", 0),
                "Skill Coverage (%)": item.get("skill_coverage", 0),
                "Semantic Similarity (%)": item.get("semantic_similarity"),
                "Experience (years)": item.get("experience_years", 0),
                "Matched Skills": ", ".join(item.get("matched_skills", [])),
                "Missing Skills": ", ".join(item.get("missing_skills", [])),
                "Resume File": item.get("original_filename", ""),
            }
        )
    return pd.DataFrame(rows)


def process_screening(job_title, job_description, uploaded_files, required_years):
    parsed_candidates = []
    file_metadata = []
    errors = []

    for uploaded_file in uploaded_files:
        try:
            # Store a validated copy in the local uploads folder.
            saved_path = save_uploaded_resume(uploaded_file)

            # Parse the uploaded PDF using the existing parser.
            candidate = parse_resume(uploaded_file)

            if not candidate.get("raw_text", "").strip():
                raise ValueError(
                    "No selectable text found. This may be a scanned PDF."
                )

            candidate["source_filename"] = uploaded_file.name
            candidate["saved_path"] = saved_path
            parsed_candidates.append(candidate)

            file_metadata.append(
                {
                    "key": (
                        candidate.get("name", "Unknown"),
                        candidate.get("email", "Not Found"),
                    ),
                    "filename": uploaded_file.name,
                    "saved_path": saved_path,
                }
            )

        except Exception as exc:
            errors.append(f"{uploaded_file.name}: {exc}")

    if not parsed_candidates:
        return [], errors

    # Use the existing ranking engine. It performs skill coverage,
    # TF-IDF + Sentence Transformer similarity, and weighted ranking.
    ranked_results = rank_candidates(
        parsed_candidates,
        job_description,
        required_years=required_years,
    )

    metadata_lookup = {}
    for metadata in file_metadata:
        metadata_lookup.setdefault(metadata["key"], []).append(metadata)

    for result in ranked_results:
        key = (
            result.get("candidate_name", "Unknown"),
            result.get("email", "Not Found"),
        )
        matches = metadata_lookup.get(key, [])
        if matches:
            metadata = matches.pop(0)
            result["original_filename"] = metadata["filename"]
            result["saved_path"] = metadata["saved_path"]

    session_id = save_screening_results(
        job_title=job_title,
        job_description=job_description,
        results=ranked_results,
    )

    return (ranked_results, session_id), errors


def render_results(results, job_title="", session_id=None):
    if not results:
        st.info("No screening results are available yet.")
        return

    df = results_to_dataframe(results)

    st.subheader("Screening overview")
    top_score = float(df["Final Match (%)"].max())
    average_score = float(df["Final Match (%)"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates analyzed", len(df))
    c2.metric("Top match", f"{top_score:.1f}%")
    c3.metric("Average match", f"{average_score:.1f}%")
    c4.metric("Screening session", session_id if session_id else "History")

    st.subheader("Candidate ranking")
    display_columns = [
        "Rank",
        "Candidate",
        "Final Match (%)",
        "Skill Coverage (%)",
        "Semantic Similarity (%)",
        "Experience (years)",
    ]
    st.dataframe(
        df[display_columns],
        width="stretch",
        hide_index=True,
    )

    chart_df = df[["Candidate", "Final Match (%)"]].set_index("Candidate")
    st.subheader("Candidate match comparison")
    st.bar_chart(chart_df, y="Final Match (%)")

    st.subheader("Detailed candidate analysis")
    for candidate in results:
        candidate_name = candidate.get("candidate_name", "Unknown")
        score = candidate.get("final_score", 0)
        filename = candidate.get("original_filename", "")
        label = f"#{candidate.get('rank', '-')} — {candidate_name} | {score:.1f}%"
        if filename:
            label += f" | {filename}"

        with st.expander(label):
            left, right = st.columns(2)

            with left:
                st.markdown("**Matched skills**")
                matched = candidate.get("matched_skills", [])
                if matched:
                    st.success(", ".join(matched))
                else:
                    st.write("No required skills were detected.")

            with right:
                st.markdown("**Missing skills**")
                missing = candidate.get("missing_skills", [])
                if missing:
                    st.warning(", ".join(missing))
                else:
                    st.success("All detected job skills were found.")

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Skill coverage",
                f"{candidate.get('skill_coverage', 0):.1f}%",
            )
            m2.metric(
                "TF-IDF similarity",
                f"{candidate.get('tfidf_similarity', 0):.1f}%",
            )
            semantic = candidate.get("semantic_similarity")
            m3.metric(
                "Semantic similarity",
                f"{semantic:.1f}%" if semantic is not None else "Unavailable",
            )

            st.write(
                f"**Experience detected:** "
                f"{candidate.get('experience_years', 0)} years"
            )
            st.caption(
                "Experience extraction detects explicitly stated durations; "
                "it may not capture every employment period."
            )

            explanation_key = (
                session_id,
                candidate.get("rank"),
                candidate_name,
            )
            if st.button(
                "Generate candidate explanation",
                key=f"explain_{explanation_key}",
            ):
                with st.spinner("Preparing candidate explanation..."):
                    explanation = generate_candidate_explanation(candidate)
                    st.session_state.latest_explanations[
                        str(explanation_key)
                    ] = explanation

            saved_explanation = st.session_state.latest_explanations.get(
                str(explanation_key)
            )
            if saved_explanation:
                mode = saved_explanation.get("mode", "UNKNOWN MODE")
                if saved_explanation.get("is_genai"):
                    st.success(f"Explanation mode: {mode}")
                else:
                    st.info(
                        f"Explanation mode: {mode}. "
                        "This is a rule-based fallback, not an LLM-generated response."
                    )
                st.markdown(saved_explanation.get("explanation", ""))

    st.subheader("Download screening report")
    csv_data = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Download candidate report (CSV)",
        data=csv_data,
        file_name="resume_screening_report.csv",
        mime="text/csv",
    )

    st.caption(
        "Important: Matching scores are screening indicators, not validated "
        "predictions of job performance or hiring recommendations. A human "
        "recruiter must verify extracted information and make all decisions."
    )


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
show_header()

with st.sidebar:
    st.title("Recruiter Menu")
    page = st.radio(
        "Navigate",
        [
            "New Screening",
            "Dashboard",
            "Screening History",
            "Stored Resumes",
            "About Project",
        ],
    )

    st.divider()
    st.caption("Local development mode")
    st.caption("Files: local uploads folder")
    st.caption("Database: SQLite")


# ---------------------------------------------------------
# PAGE: NEW SCREENING
# ---------------------------------------------------------
if page == "New Screening":
    st.header("New candidate screening")
    st.write(
        "Enter the role requirements and upload multiple PDF resumes "
        "to compare candidates."
    )

    with st.form("screening_form"):
        job_title = st.text_input(
            "Job title",
            placeholder="Example: Python Developer",
        )
        job_description = st.text_area(
            "Job description",
            placeholder=(
                "Paste the complete job description, required technical "
                "skills, responsibilities and qualifications..."
            ),
            height=190,
        )
        required_years = st.number_input(
            "Required experience (years)",
            min_value=0.0,
            max_value=50.0,
            value=0.0,
            step=0.5,
            help="Set 0 if the job has no specific experience requirement.",
        )
        uploaded_files = st.file_uploader(
            "Upload candidate resumes",
            type=["pdf"],
            accept_multiple_files=True,
            help="PDF only. Maximum 10 MB per file.",
        )
        submitted = st.form_submit_button(
            "Analyze and rank candidates",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not job_title.strip():
            st.error("Please enter a job title.")
        elif not job_description.strip():
            st.error("Please enter a job description.")
        elif not uploaded_files:
            st.error("Please upload at least one PDF resume.")
        else:
            try:
                with st.spinner(
                    "Parsing resumes, extracting skills and calculating "
                    "semantic similarity. The first model run may download "
                    "the Sentence Transformer model."
                ):
                    outcome, errors = process_screening(
                        job_title.strip(),
                        job_description.strip(),
                        uploaded_files,
                        required_years,
                    )

                if errors:
                    for error in errors:
                        st.warning(error)

                if outcome:
                    results, session_id = outcome
                    st.session_state.latest_results = results
                    st.session_state.latest_session_id = session_id
                    st.session_state.latest_job_title = job_title.strip()
                    st.session_state.latest_job_description = job_description.strip()
                    st.session_state.latest_explanations = {}
                    st.success(
                        f"Screening completed. Session ID: {session_id}"
                    )
                    render_results(
                        results,
                        job_title=job_title,
                        session_id=session_id,
                    )
                else:
                    st.error(
                        "No readable resumes could be analyzed. "
                        "Try text-based PDFs rather than scanned image-only PDFs."
                    )

            except Exception as exc:
                st.error(f"Screening failed: {exc}")
                st.exception(exc)


# ---------------------------------------------------------
# PAGE: DASHBOARD
# ---------------------------------------------------------
elif page == "Dashboard":
    st.header("Recruiter dashboard")

    history = get_screening_history()
    total_sessions = len(history)
    total_candidates = sum(
        int(item.get("candidate_count", 0)) for item in history
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Screening sessions", total_sessions)
    c2.metric("Candidates screened", total_candidates)
    c3.metric(
        "Stored PDF resumes",
        len(get_saved_resumes()),
    )

    st.subheader("Latest screening results")
    latest = st.session_state.latest_results

    if latest:
        render_results(
            latest,
            job_title=st.session_state.latest_job_title,
            session_id=st.session_state.latest_session_id,
        )
    elif history:
        st.info(
            "Your previous screening sessions are saved. "
            "Open Screening History to view their candidate results."
        )
        st.dataframe(
            pd.DataFrame(history),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No screening sessions yet. Start with New Screening.")


# ---------------------------------------------------------
# PAGE: SCREENING HISTORY
# ---------------------------------------------------------
elif page == "Screening History":
    st.header("Screening history")
    history = get_screening_history()

    if not history:
        st.info("No saved screening sessions found.")
    else:
        history_df = pd.DataFrame(history)
        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True,
        )

        session_options = {
            (
                f"Session {item['id']} | {item['job_title']} | "
                f"{item['candidate_count']} candidates | {item['created_at']}"
            ): item["id"]
            for item in history
        }

        selected_label = st.selectbox(
            "Select a screening session",
            list(session_options.keys()),
        )
        selected_session_id = session_options[selected_label]

        session_results = get_session_results(selected_session_id)
        if session_results:
            st.subheader(f"Results for session {selected_session_id}")
            # Database history stores the screening metrics and skill lists.
            render_results(
                session_results,
                session_id=selected_session_id,
            )
        else:
            st.info("This session contains no saved candidate results.")

        with st.expander("Delete a screening session"):
            st.warning(
                "Deleting a session permanently removes its database record "
                "and associated candidate results. It does not delete uploaded PDFs."
            )
            confirm_delete = st.checkbox(
                "I understand and want to delete this screening session.",
                key=f"confirm_delete_{selected_session_id}",
            )
            if st.button(
                "Delete selected session",
                disabled=not confirm_delete,
                type="secondary",
            ):
                if delete_screening_session(selected_session_id):
                    st.success("Screening session deleted.")
                    st.rerun()
                else:
                    st.error("Session could not be deleted.")


# ---------------------------------------------------------
# PAGE: STORED RESUMES
# ---------------------------------------------------------
elif page == "Stored Resumes":
    st.header("Locally stored resumes")
    st.caption(
        "These PDF files are stored in the project's uploads folder on this computer."
    )

    saved_files = get_saved_resumes()

    if not saved_files:
        st.info("No resumes are currently stored.")
    else:
        for path in saved_files:
            col1, col2, col3 = st.columns([5, 2, 1])
            with col1:
                st.write(f"📄 {path.name}")
            with col2:
                st.write(f"{path.stat().st_size / 1024:.1f} KB")
            with col3:
                if st.button("Delete", key=f"delete_{path.name}"):
                    try:
                        delete_saved_resume(str(path))
                        st.success(f"Deleted {path.name}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not delete file: {exc}")


# ---------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------
elif page == "About Project":
    st.header("About the system")

    st.markdown(
        """
        **AI-Based Resume Screening System** is a recruiter-support prototype
        that compares uploaded resumes with a supplied job description.

        **Technology stack**
        - Python and Streamlit for the application interface
        - PyPDF for PDF text extraction
        - NLP preprocessing and skill normalization
        - TF-IDF and cosine similarity for lexical matching
        - Sentence Transformers for semantic similarity
        - Weighted ranking using skill coverage, text similarity and
          optionally detected experience coverage
        - SQLite for screening sessions and candidate result history
        - Local file storage for uploaded PDF resumes
        - Optional OpenAI Responses API integration for candidate explanations
        """
    )

    st.info(
        "When no OpenAI API key is configured, the explanation module uses "
        "a clearly labelled local rule-based fallback. This fallback is not GenAI."
    )

    st.warning(
        "This prototype should not make autonomous hiring decisions. "
        "Automated scores can be incomplete or inaccurate. Recruiters must "
        "review original resumes, validate extracted data and apply fair, "
        "job-related criteria."
    )

    st.markdown("**Local storage locations**")
    st.code(
        "uploads/                  # Uploaded PDF resumes\n"
        "data/resume_screening.db # SQLite screening database"
    )

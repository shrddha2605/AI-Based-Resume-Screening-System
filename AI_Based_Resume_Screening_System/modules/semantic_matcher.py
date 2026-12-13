
import re
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_document(text):
    """Clean document text before vectorization."""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def calculate_tfidf_similarity(resume_text, job_text):
    """
    Calculate similarity using TF-IDF and cosine similarity.
    """

    documents = [
        clean_document(resume_text),
        clean_document(job_text)
    ]

    if not all(documents):
        return 0.0

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    try:
        vectors = vectorizer.fit_transform(documents)

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(float(similarity) * 100, 2)

    except ValueError:
        return 0.0


# Load the pretrained model only once
@lru_cache(maxsize=1)
def load_semantic_model(model_name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def calculate_semantic_similarity(
    resume_text,
    job_text,
    model_name="sentence-transformers/all-MiniLM-L6-v2"
):
    """
    Calculate contextual similarity using Sentence Transformers.
    """

    if not resume_text.strip() or not job_text.strip():
        return 0.0

    model = load_semantic_model(model_name)

    embeddings = model.encode(
        [resume_text, job_text],
        normalize_embeddings=True
    )

    similarity = float(embeddings[0] @ embeddings[1])

    # Convert cosine similarity from [-1, 1] to [0, 100]
    score = max(
        0.0,
        min(100.0, (similarity + 1) * 50)
    )

    return round(score, 2)


def compare_resume_to_job(
    resume_text,
    job_text,
    use_semantic=False
):
    """
    Main resume-job matching function.
    """

    tfidf_score = calculate_tfidf_similarity(
        resume_text,
        job_text
    )

    result = {
        "tfidf_similarity": tfidf_score,
        "semantic_similarity": None,
        "matching_score": tfidf_score,
        "matching_method": "TF-IDF"
    }

    if use_semantic:

        semantic_score = calculate_semantic_similarity(
            resume_text,
            job_text
        )

        combined_score = (
            0.4 * tfidf_score +
            0.6 * semantic_score
        )

        result.update({
            "semantic_similarity": semantic_score,
            "matching_score": round(combined_score, 2),
            "matching_method": "TF-IDF + Sentence Transformers"
        })

    return result

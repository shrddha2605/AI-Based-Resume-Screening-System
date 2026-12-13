
import re
import uuid

from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Local resume storage directory
UPLOAD_DIR = PROJECT_ROOT / "uploads"

# Maximum file size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024


def initialize_storage():
    """Create local upload directory."""

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return str(UPLOAD_DIR)


def save_uploaded_resume(uploaded_file):
    """
    Save an uploaded PDF resume locally.

    Returns the saved file path.
    """

    if uploaded_file is None:
        raise ValueError("No resume uploaded.")

    original_name = Path(
        uploaded_file.name
    ).name

    if Path(original_name).suffix.lower() != ".pdf":
        raise ValueError("Only PDF resumes are supported.")

    file_data = uploaded_file.getvalue()

    if not file_data:
        raise ValueError("Uploaded file is empty.")

    if len(file_data) > MAX_FILE_SIZE:
        raise ValueError("File size must be below 10 MB.")

    # Verify that the uploaded file has a PDF signature
    if not file_data.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    # Sanitize the original filename
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        Path(original_name).stem
    )[:60]

    # Generate unique filename
    unique_id = uuid.uuid4().hex

    stored_name = f"{safe_name}_{unique_id}.pdf"

    initialize_storage()

    file_path = UPLOAD_DIR / stored_name

    # Save file locally
    file_path.write_bytes(file_data)

    return str(file_path)


def get_saved_resumes():
    """List saved PDF resumes."""

    initialize_storage()

    return sorted(
        UPLOAD_DIR.glob("*.pdf")
    )


def delete_saved_resume(file_path):
    """Delete a resume stored inside uploads folder."""

    path = Path(file_path).resolve()

    if path.parent != UPLOAD_DIR.resolve():
        raise ValueError("Invalid resume storage path.")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Invalid resume file type.")

    if path.exists() and path.is_file():
        path.unlink()
        return True

    return False

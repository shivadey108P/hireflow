"""Helpers for uploading resumes and saving their public URL."""

from __future__ import annotations

import mimetypes
import uuid
from pathlib import Path
from urllib import request

from utils.insert_resume_sql import save_user_record
from utils.resume_processor import extract_resume_text
from utils.pinecone_storage import store_candidate_in_pinecone

UPLOAD_URL = "https://catbox.moe/user/api.php"


def _build_upload_body(file_name: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = f"----ResumeBoundary{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"

    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="reqtype"\r\n\r\n'
            f"fileupload\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="fileToUpload"; filename="{file_name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )

    return body, boundary


def upload_resume_to_cloud(resume_file, file_name: str | None = None) -> str:
    """Upload a local path or Streamlit uploaded file and return the public URL."""
    if isinstance(resume_file, (str, Path)):
        file_path = Path(resume_file).expanduser()
        file_name = file_path.name
        file_bytes = file_path.read_bytes()
    else:
        file_name = file_name or getattr(resume_file, "name", "resume.pdf")
        if hasattr(resume_file, "seek"):
            resume_file.seek(0)
        file_bytes = resume_file.read()

    body, boundary = _build_upload_body(file_name=file_name, file_bytes=file_bytes)
    http_request = request.Request(
        UPLOAD_URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    with request.urlopen(http_request) as response:
        public_url = response.read().decode("utf-8").strip()

    if not public_url:
        raise ValueError("Upload completed but no public URL was returned.")

    return public_url


def upload_resume_and_save_url(
    user_id: str,
    resume_file,
    file_name: str | None = None,
) -> str:
    """Upload a resume, store in Pinecone, and save the returned URL for the given user."""
    public_url = upload_resume_to_cloud(resume_file=resume_file, file_name=file_name)

    if isinstance(resume_file, (str, Path)):
        file_path = Path(resume_file).expanduser()
    else:
        file_path = None

    try:
        if file_path and file_path.exists():
            resume_text = extract_resume_text(file_path)
        elif hasattr(resume_file, "read"):
            import tempfile

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(resume_file.read())
                tmp_path = tmp.name
            resume_text = extract_resume_text(tmp_path)
            Path(tmp_path).unlink()
        else:
            resume_text = ""

        if resume_text:
            store_candidate_in_pinecone(
                candidate_email=user_id,
                resume_text=resume_text,
                resume_url=public_url,
            )
    except Exception as e:
        print(f"Error storing candidate in Pinecone: {e}")

    save_user_record(user_id=user_id, file_link=public_url)
    return public_url

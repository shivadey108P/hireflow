"""Resume text extraction utilities."""

from __future__ import annotations

from pathlib import Path
import pymupdf


def extract_resume_text(file_path: str | Path) -> str:
    """Extract text from PDF resume."""
    file_path = Path(file_path).expanduser()

    if file_path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(file_path)
    else:
        return extract_text_from_file(file_path)


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract text from PDF file."""
    doc = pymupdf.open(file_path)
    pages = []

    for page in doc:
        pages.append(page.get_text())

    doc.close()

    resume_text = " ".join(line.replace("\n", " ") for line in pages)
    return resume_text


def extract_text_from_file(file_path: Path) -> str:
    """Extract text from DOC/DOCX file."""
    try:
        import docx

        doc = docx.Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs]
        return " ".join(paragraphs)
    except Exception:
        with open(file_path, "r", encoding="latin1") as f:
            return f.read()

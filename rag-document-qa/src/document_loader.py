"""
document_loader.py
Handles loading and extracting text from PDF and TXT files.
"""

from pathlib import Path
import PyPDF2


def load_pdf(file_path: str) -> str:
    """Extract text from a PDF file page by page."""
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            extracted = page.extract_text()
            if extracted:
                text += f"\n[Page {i + 1}]\n{extracted}\n"
    return text


def load_txt(file_path: str) -> str:
    """Load plain text or markdown files."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_document(file_path: str) -> str:
    """
    Load a document based on its file extension.
    Supports: .pdf, .txt, .md
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext in [".txt", ".md"]:
        return load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .txt, .md")

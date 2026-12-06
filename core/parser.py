"""Text extraction from PDF / DOCX / TXT uploads."""
from __future__ import annotations

import io
import re


class ParseError(Exception):
    """Raised when a document cannot be read."""


def _clean(text: str) -> str:
    text = text.replace("\x00", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    # repair common PDF artefacts: "hands -on" -> "hands-on", "real -world" -> "real-world"
    text = re.sub(r"(?<=\w) -(?=\w)", "-", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise ParseError("The PDF is password protected.") from exc
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - skip unreadable page
                pages.append("")
    except PdfReadError as exc:
        raise ParseError(f"Could not read the PDF: {exc}") from exc
    return "\n".join(pages)


def _read_docx(data: bytes) -> str:
    from docx import Document

    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Could not read the DOCX file: {exc}") from exc
    parts: list[str] = []
    # walk the body in order so tables stay in position
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            parts.append(Paragraph(child, doc).text)
        elif tag == "tbl":
            for row in Table(child, doc).rows:
                seen, cells = set(), []
                for c in row.cells:
                    if id(c._tc) in seen:
                        continue
                    seen.add(id(c._tc))
                    t = c.text.strip()
                    if t:
                        cells.append(t)
                if cells:
                    parts.append(" | ".join(cells))
    for section in doc.sections:  # headers often hold name/contact info
        for p in section.header.paragraphs:
            if p.text.strip():
                parts.insert(0, p.text)
    return "\n".join(parts)


def extract_text(filename: str, data: bytes) -> str:
    """Return cleaned plain text for a PDF, DOCX or TXT file."""
    if not data:
        raise ParseError("The uploaded file is empty.")
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        raw = _read_pdf(data)
    elif name.endswith(".docx"):
        raw = _read_docx(data)
    elif name.endswith((".txt", ".md")):
        raw = data.decode("utf-8", errors="ignore")
    elif name.endswith(".doc"):
        raise ParseError("Legacy .doc files are not supported. Please save as DOCX or PDF.")
    else:
        raise ParseError("Unsupported file type. Upload a PDF, DOCX or TXT file.")
    text = _clean(raw)
    if len(text) < 30:
        raise ParseError(
            "Almost no text could be extracted. The file may be a scanned image - "
            "please upload a text-based PDF/DOCX."
        )
    return text

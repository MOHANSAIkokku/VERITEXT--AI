"""Document validation and text extraction for PDF, DOCX and TXT uploads.

Uploaded bytes are parsed fully in memory. Nothing is written to disk and nothing is
executed, so there is no temporary file to clean up and no permanent storage of content.
"""
from __future__ import annotations

import io
import os
import re
from typing import Optional

from ..config import get_settings
from ..errors import FileProcessingError, FileTooLargeError, InputError, UnsupportedFileError

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

_MIME_BY_EXT = {
    ".pdf": {"application/pdf", "application/x-pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/x-zip-compressed",
    },
    ".txt": {"text/plain"},
}
_GENERIC_MIME = {"", "application/octet-stream"}


def sanitize_filename(name: Optional[str]) -> str:
    name = os.path.basename((name or "").replace("\\", "/")).strip()
    name = re.sub(r"[\x00-\x1f]", "", name)
    return name[:120] or "uploaded-file"


def validate_upload(filename: str, content_type: Optional[str], data: bytes) -> str:
    """Validate extension, MIME type, size and magic bytes. Returns the extension."""
    settings = get_settings()
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileError("Unsupported file type. Please upload a PDF, DOCX or TXT file.")

    ctype = (content_type or "").split(";")[0].strip().lower()
    if ctype not in _GENERIC_MIME and ctype not in _MIME_BY_EXT[ext]:
        raise UnsupportedFileError(
            f"The file's content type ({ctype}) does not match its extension ({ext})."
        )

    if len(data) == 0:
        raise FileProcessingError("The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError(f"File is too large. The maximum size is {settings.max_upload_mb} MB.")

    if ext == ".pdf" and not data[:1024].lstrip().startswith(b"%PDF"):
        raise FileProcessingError("This file is not a valid PDF (it may be corrupted or renamed).")
    if ext == ".docx" and not data.startswith(b"PK"):
        raise FileProcessingError("This file is not a valid DOCX document (it may be corrupted or renamed).")
    return ext


def _extract_pdf(data: bytes) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover
        raise FileProcessingError("PDF support is not installed on the server (PyMuPDF missing).") from exc

    settings = get_settings()
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise FileProcessingError("The PDF could not be opened. It may be corrupted.") from exc

    try:
        if doc.needs_pass:
            raise FileProcessingError("The PDF is password-protected and cannot be read.")
        if doc.page_count > settings.max_pdf_pages:
            raise FileProcessingError(
                f"The PDF has {doc.page_count} pages; the limit is {settings.max_pdf_pages}."
            )
        pages = []
        for page in doc:
            blocks = page.get_text("blocks", sort=True)
            texts = []
            for block in blocks:
                # block = (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
                if len(block) >= 7 and block[6] != 0:
                    continue
                btxt = re.sub(r"\s*\n\s*", " ", block[4]).strip()
                if btxt:
                    texts.append(btxt)
            if texts:
                pages.append("\n\n".join(texts))
        return "\n\n".join(pages)
    except FileProcessingError:
        raise
    except Exception as exc:
        raise FileProcessingError("Failed to extract text from the PDF.") from exc
    finally:
        doc.close()


def _extract_docx(data: bytes) -> str:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise FileProcessingError("DOCX support is not installed on the server (python-docx missing).") from exc

    try:
        document = docx.Document(io.BytesIO(data))
        parts = []
        for child in document.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                text = Paragraph(child, document).text.strip()
                if text:
                    parts.append(text)
            elif tag == "tbl":
                table = Table(child, document)
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" ".join(cells))
        return "\n\n".join(parts)
    except Exception as exc:
        raise FileProcessingError("The DOCX file could not be read. It may be corrupted.") from exc


def _extract_txt(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    else:
        encodings = ["utf-8-sig", "cp1252", "latin-1"]
    for enc in encodings:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise FileProcessingError("The text file encoding could not be determined.")


def extract_text(filename: str, content_type: Optional[str], data: bytes) -> str:
    """Validate the upload and return its extracted text."""
    ext = validate_upload(filename, content_type, data)
    if ext == ".pdf":
        text = _extract_pdf(data)
    elif ext == ".docx":
        text = _extract_docx(data)
    else:
        text = _extract_txt(data)

    if len(text.strip()) < 5:
        if ext == ".pdf":
            raise FileProcessingError(
                "No extractable text was found. This PDF may be a scanned image; OCR is not supported."
            )
        raise InputError("No readable text was found in the file.")
    return text

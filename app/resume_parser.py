"""Resume file -> text -> structured ResumeProfile (LLM structured output)."""
from __future__ import annotations

import io

from app import llm
from app.schemas import ResumeProfile

MAX_RESUME_CHARS = 60_000

SYSTEM = """You convert resumes into structured JSON.

Rules:
- Use only information that appears in the resume. If a field is not stated, use null (or an
  empty list). Do not guess emails, phone numbers, dates or degrees.
- Copy names, titles, companies and institutions as written (fix only obvious OCR spacing).
- skills: list each distinct skill/tool/technology once, in its common name
  (e.g. "PostgreSQL", "React", "Project Management"). Include skills named in the experience
  section, not just a skills section.
- total_years_experience: sum of non-overlapping full-time professional roles, rounded to
  one decimal. Exclude internships and education. null if dates are missing.
- desired_roles: only if the resume states an objective or target role.
"""


class ResumeError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(parts)
    elif name.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise ResumeError("Unsupported file type. Upload a PDF, DOCX or TXT file.")
    text = text.strip()
    if len(text) < 50:
        raise ResumeError("Could not extract text (is the PDF a scanned image?).")
    if len(text) > MAX_RESUME_CHARS:
        raise ResumeError(f"Resume text is {len(text)} characters; the limit is {MAX_RESUME_CHARS}.")
    return text


def parse_resume_text(text: str, model: str | None = None) -> ResumeProfile:
    return llm.parse(
        ResumeProfile,
        model=model,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"<resume>\n{text}\n</resume>"}],
    )

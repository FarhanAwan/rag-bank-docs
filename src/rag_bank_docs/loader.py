"""Load bank policy documents into Document objects with metadata and numbered sections.

Supported files:
    .md / .txt   standard library only (the sample data in data/policies/)
    .pdf         needs `pypdf` (in requirements-dev.txt); one Section per page

Each Markdown file starts with a title line and a small header block ("Key: value" lines):
Document ID, Owner, Effective date, Classification. Headings like "## 4. Timelines" become
Sections, so a later answer can cite "POL-CARD-007 §4 Timelines". The metadata matters for a
bank: Classification drives who may see a document, Effective date tells which version is
current, Document ID is what an auditor looks up.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADER_KEYS = {"document id": "doc_id", "owner": "owner", "effective date": "effective_date",
               "classification": "classification", "note": "note"}
HEADING = re.compile(r"^##\s+(?:(\d+)\.\s*)?(.+?)\s*$", re.M)


def estimate_tokens(text):
    """About 4 characters per token for English (the same rule as agent-from-scratch day03)."""
    return max(1, round(len(text) / 4)) if text else 0


@dataclass
class Section:
    number: str          # "4", or "p3" for PDF page 3
    heading: str
    text: str

    @property
    def tokens(self):
        return estimate_tokens(self.text)


@dataclass
class Document:
    doc_id: str
    title: str
    source: str          # file path relative to the data folder
    text: str
    metadata: dict = field(default_factory=dict)
    sections: list = field(default_factory=list)

    @property
    def tokens(self):
        return estimate_tokens(self.text)

    def cite(self, section):
        return f"{self.doc_id} §{section.number} {section.heading}"


def parse_markdown(text, source):
    lines = text.splitlines()
    title = next((ln.lstrip("# ").strip() for ln in lines if ln.startswith("# ")), Path(source).stem)
    metadata = {}
    for ln in lines[1:15]:                                 # header block near the top
        key, sep, value = ln.partition(":")
        if sep and key.strip().lower() in HEADER_KEYS:
            metadata[HEADER_KEYS[key.strip().lower()]] = value.strip()
    sections = []
    matches = list(HEADING.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        sections.append(Section(number=m.group(1) or str(i + 1), heading=m.group(2), text=body))
    doc_id = metadata.pop("doc_id", Path(source).stem)
    return Document(doc_id=doc_id, title=title, source=source, text=text,
                    metadata=metadata, sections=sections)


def parse_pdf(path, source):
    try:
        from pypdf import PdfReader
    except ImportError as err:
        raise RuntimeError("PDF support needs `pip install pypdf`") from err
    reader = PdfReader(str(path))
    sections = [Section(number=f"p{i}", heading=f"page {i}", text=(page.extract_text() or "").strip())
                for i, page in enumerate(reader.pages, 1)]
    text = "\n\n".join(s.text for s in sections)
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else Path(path).stem)
    return Document(doc_id=Path(path).stem, title=title, source=source, text=text,
                    metadata={"pages": len(sections)}, sections=sections)


def load_documents(folder, allowed_classifications=None):
    """Read every .md, .txt and .pdf under `folder` (sorted, so runs are repeatable).

    allowed_classifications: e.g. {"Public"} for a customer-facing bot. Documents with another
    classification are skipped here, before they can ever reach an index or a prompt.
    None = no filter; an empty list allows nothing.
    """
    folder = Path(folder)
    docs = []
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            continue
        source = path.relative_to(folder).as_posix()
        if suffix == ".pdf":
            doc = parse_pdf(path, source)
        else:
            doc = parse_markdown(path.read_text(encoding="utf-8"), source)
        if allowed_classifications is not None and doc.metadata.get("classification") not in allowed_classifications:
            continue
        docs.append(doc)
    return docs

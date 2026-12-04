"""Split policy documents into chunks small enough to embed and to paste into a prompt.

Why chunk at all? The book's RAG example embeds whole one-line documents (p. 207-208). Real
policies are pages long: one vector for a whole policy blurs every topic in it together, and
pasting a whole policy into the prompt wastes the context window. So each section is cut into
chunks of at most `max_words` words, and neighbouring chunks share `overlap_words` words, so a
sentence that falls on a boundary is still whole in at least one chunk.

Rules (own design, not from the book):
- Never cross a section boundary: every chunk belongs to one section, so it can be cited as
  "POL-CARD-007 §4 Timelines".
- Cut between lines and sentences, not inside them (a table row stays whole).
- A chunk that holds table rows also gets the table's header row, so "Within 10 working days"
  still says which column (provisional credit or final resolution) it belongs to.
- Overlap is made of whole lines/sentences from the end of the previous chunk, up to
  `overlap_words` words.
- `max_words=0` means "one chunk per section" (section chunking).

Words, not tokens, keep it simple: English text is about 1.3 tokens per word.
"""
import hashlib
import re
from dataclasses import dataclass, field

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
TABLE_RULE = re.compile(r"^\|?\s*:?-{3,}")


@dataclass
class Chunk:
    chunk_id: str        # "POL-CARD-007#4.2" = document, section, chunk number in the section
    doc_id: str
    section: str         # section number, "4"
    heading: str
    text: str            # what the LLM reads (and what we cite)
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self):
        return f"{self.doc_id} §{self.section} {self.heading}"

    @property
    def words(self):
        return len(self.text.split())

    def embed_text(self):
        """Text that gets embedded: a short header (title > heading) + the chunk, with table
        rows spelled out. The header puts "10 working days" in its context: card disputes."""
        body = "\n".join(readable_lines(self.text))
        return f"{self.metadata.get('title', self.doc_id)} > {self.heading}\n{body}"


def readable_lines(text):
    """Chunk text -> sentences, and table rows as plain sentences ("Column: value; ...").
    A table row means little without its header; spelled out, an embedding model reads it better."""
    header, out = None, []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if header is None:
                header = cells
            else:
                out.append("; ".join(f"{h}: {c}" for h, c in zip(header, cells)))
            continue
        header = None
        out += [s.strip("- ").strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip("- ").strip()]
    return out


@dataclass
class _Unit:                 # one line or sentence: the smallest piece we never cut
    text: str
    words: int
    table_header: str = ""   # header row of the table this row belongs to ("" if not a table row)


def _units(section_text, max_words):
    units, header, prev_line = [], "", ""
    for line in section_text.splitlines():
        line = line.strip()
        if not line:
            header = ""
            continue
        if TABLE_RULE.match(line):          # "|---|---|": previous line was the table header
            header = prev_line
            continue
        if line.startswith("|") and header:
            units.append(_Unit(line, len(line.split()), header))
        elif line.startswith("|"):          # header row itself: kept, it starts the table
            units.append(_Unit(line, len(line.split())))
        else:
            parts = SENTENCE_END.split(line) if max_words and len(line.split()) > max_words else [line]
            for part in parts:
                words = part.split()
                step = max_words or len(words) or 1
                for i in range(0, len(words), step):          # very long sentence: hard cut
                    piece = " ".join(words[i:i + step])
                    units.append(_Unit(piece, len(piece.split())))
        prev_line = line
    return units


def _pack(units, max_words, overlap_words):
    """Greedy packing of units into chunks, with whole-unit overlap."""
    if not max_words:
        return [units] if units else []
    chunks, current = [], []
    for unit in units:
        size = sum(u.words for u in current)
        new_part = [u for u in current if not getattr(u, "_carried", False)]
        if current and new_part and size + unit.words > max_words:
            chunks.append(current)
            carried, total = [], 0
            for u in reversed(current):                  # overlap: last lines of this chunk
                if total + u.words > overlap_words:
                    break
                carried.insert(0, _Unit(u.text, u.words, u.table_header))
                total += u.words
            for u in carried:
                u._carried = True
            current = carried
        current.append(unit)
    if current and any(not getattr(u, "_carried", False) for u in current):
        chunks.append(current)
    return chunks


def _render(units):
    lines = []
    for u in units:
        if u.table_header and u.table_header not in lines:
            lines.append(u.table_header)
        lines.append(u.text)
    return "\n".join(lines)


def chunk_document(doc, max_words=40, overlap_words=10):
    """Return the Chunks of one Document (see module docstring for the rules)."""
    if overlap_words >= max_words > 0:
        raise ValueError("overlap_words must be smaller than max_words")
    base = {"title": doc.title, "source": doc.source, **doc.metadata}
    chunks = []
    for sec in doc.sections:
        groups = _pack(_units(sec.text, max_words), max_words, overlap_words)
        for i, group in enumerate(groups, 1):
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{sec.number}.{i}", doc_id=doc.doc_id, section=sec.number,
                heading=sec.heading, text=_render(group),
                metadata={**base, "part": i, "parts": len(groups)}))
    return chunks


def chunk_documents(docs, max_words=40, overlap_words=10):
    return [c for d in docs for c in chunk_document(d, max_words, overlap_words)]


def document_hash(doc, max_words, overlap_words):
    """Fingerprint of a document AND the chunking settings: if either changes, re-index."""
    h = hashlib.sha256(doc.text.encode("utf-8"))
    h.update(f"|{max_words}|{overlap_words}".encode())
    return h.hexdigest()[:16]

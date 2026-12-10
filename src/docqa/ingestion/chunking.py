"""Structure-aware chunking.

1. Split the document into sections at markdown headings, so a chunk never mixes topics.
2. Pack whole sentences into chunks up to `max_chars`, carrying `overlap` sentences
   forward so facts that span a boundary are still retrievable.
3. Hard-split any single sentence that is longer than `max_chars`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from docqa.text import split_sentences

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True, slots=True)
class TextChunk:
    text: str
    heading: str | None


@dataclass(frozen=True, slots=True)
class Section:
    heading: str | None
    body: str


def split_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    heading: str | None = None
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(heading, body))

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            buf = []
            heading = match.group(2).strip()
        else:
            buf.append(line)
    flush()
    return sections


def chunk_text(text: str, *, max_chars: int = 700, overlap: int = 1) -> list[TextChunk]:
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    chunks: list[TextChunk] = []
    for section in split_sections(text):
        sentences = _bounded_sentences(section.body, max_chars)
        for group in _pack(sentences, max_chars, overlap):
            chunks.append(TextChunk(text=" ".join(group), heading=section.heading))
    return chunks


def _bounded_sentences(body: str, max_chars: int) -> list[str]:
    out: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        for sentence in split_sentences(" ".join(paragraph.split())):
            if len(sentence) <= max_chars:
                out.append(sentence)
            else:
                out += _hard_split(sentence, max_chars)
    return out


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for word in sentence.split():
        if current and size + len(word) + 1 > max_chars:
            pieces.append(" ".join(current))
            current, size = [], 0
        current.append(word[:max_chars])
        size += len(word) + 1
    if current:
        pieces.append(" ".join(current))
    return pieces


def _pack(sentences: list[str], max_chars: int, overlap: int) -> list[list[str]]:
    groups: list[list[str]] = []
    current: list[str] = []
    for sentence in sentences:
        projected = sum(len(s) + 1 for s in current) + len(sentence)
        if current and projected > max_chars:
            groups.append(current)
            carry = current[-overlap:] if overlap else []
            # Only carry overlap if it still leaves room for the new sentence.
            while carry and sum(len(s) + 1 for s in carry) + len(sentence) > max_chars:
                carry = carry[1:]
            current = list(carry)
        current.append(sentence)
    if current:
        groups.append(current)
    return groups

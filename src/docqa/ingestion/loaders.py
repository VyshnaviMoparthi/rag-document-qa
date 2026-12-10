"""Turn files and uploads into (title, text) pairs."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from docqa.text import clean_text

SUPPORTED_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".pdf"})


class UnsupportedFileError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    title: str
    text: str
    source: str


def load_bytes(data: bytes, filename: str) -> LoadedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFileError(
            f"unsupported file type {suffix or '(none)'}; use one of {sorted(SUPPORTED_SUFFIXES)}"
        )
    text = _pdf_to_text(data) if suffix == ".pdf" else _decode(data)
    text = clean_text(text)
    if not text:
        raise UnsupportedFileError(f"{filename} has no extractable text")
    return LoadedDocument(title=_title(text, filename), text=text, source=filename)


def load_path(path: Path) -> LoadedDocument:
    return load_bytes(path.read_bytes(), path.name)


def iter_paths(paths: list[Path]) -> list[Path]:
    """Expand folders into the supported files inside them, sorted for stable ingest order."""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found += sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        elif path.suffix.lower() in SUPPORTED_SUFFIXES:
            found.append(path)
    return found


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader  # imported lazily: only needed for PDFs

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _title(text: str, filename: str) -> str:
    for line in text.splitlines()[:5]:
        if line.startswith("# "):
            return line[2:].strip()
    return Path(filename).stem.replace("-", " ").replace("_", " ").strip().title()

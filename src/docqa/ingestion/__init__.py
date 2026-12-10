"""Loading and chunking documents."""

from docqa.ingestion.chunking import TextChunk, chunk_text, split_sections
from docqa.ingestion.loaders import (
    SUPPORTED_SUFFIXES,
    LoadedDocument,
    UnsupportedFileError,
    iter_paths,
    load_bytes,
    load_path,
)

__all__ = [
    "SUPPORTED_SUFFIXES",
    "LoadedDocument",
    "TextChunk",
    "UnsupportedFileError",
    "chunk_text",
    "iter_paths",
    "load_bytes",
    "load_path",
    "split_sections",
]

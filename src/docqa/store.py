"""Document store: owns documents, chunks and both indexes, and keeps them in sync.

All mutations go through one lock, and every write to disk is atomic (write to a temp
file, then rename), so a crash mid-save never leaves a half-written index behind.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docqa.embeddings.base import Embedder, Matrix, Vector
from docqa.guardrails import looks_like_injection
from docqa.index import BM25Index, VectorIndex
from docqa.ingestion import TextChunk, chunk_text
from docqa.models import Chunk, Document
from docqa.text import tokenize

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1


class IndexMismatchError(RuntimeError):
    """The saved index was built with a different embedder."""


@dataclass(frozen=True, slots=True)
class IngestResult:
    document: Document
    created: bool  # False when identical content was already indexed


class DocumentStore:
    def __init__(
        self, embedder: Embedder, *, chunk_max_chars: int = 700, chunk_overlap: int = 1
    ) -> None:
        self.embedder = embedder
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap = chunk_overlap
        self._docs: dict[str, Document] = {}
        self._chunks: dict[str, Chunk] = {}
        self._by_hash: dict[str, str] = {}
        self._vectors = VectorIndex(embedder.dim)
        self._bm25 = BM25Index()
        self._lock = threading.RLock()

    # ----- reads -----
    @property
    def bm25(self) -> BM25Index:
        return self._bm25

    @property
    def vectors(self) -> VectorIndex:
        return self._vectors

    def documents(self) -> list[Document]:
        with self._lock:
            return sorted(self._docs.values(), key=lambda d: d.created_at)

    def document(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def chunk(self, chunk_id: str) -> Chunk:
        return self._chunks[chunk_id]

    def chunk_vector(self, chunk_id: str) -> Vector:
        return self._vectors.vector(chunk_id)

    @property
    def n_chunks(self) -> int:
        return len(self._chunks)

    # ----- writes -----
    def add(
        self, *, title: str, text: str, source: str, metadata: dict[str, str] | None = None
    ) -> IngestResult:
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        with self._lock:
            if existing := self._by_hash.get(content_hash):
                return IngestResult(self._docs[existing], created=False)

            doc_id = f"doc_{content_hash[:12]}"
            pieces = chunk_text(text, max_chars=self.chunk_max_chars, overlap=self.chunk_overlap)
            if not pieces:
                raise ValueError("document has no text to index")
            chunks = [self._make_chunk(doc_id, i, p) for i, p in enumerate(pieces)]
            # Embed the heading with the text: it carries topic words the body may omit.
            vectors = self.embedder.embed([_embed_text(c) for c in chunks])

            self._vectors.add([c.id for c in chunks], vectors)
            for chunk in chunks:
                self._chunks[chunk.id] = chunk
                self._bm25.add(chunk.id, tokenize(_embed_text(chunk)))
            doc = Document(
                id=doc_id,
                title=title,
                source=source,
                content_hash=content_hash,
                n_chunks=len(chunks),
                metadata=metadata or {},
            )
            self._docs[doc_id] = doc
            self._by_hash[content_hash] = doc_id
            flagged = sum(c.flagged for c in chunks)
            logger.info(
                "document indexed",
                extra={"doc_id": doc_id, "chunks": len(chunks), "flagged": flagged},
            )
            return IngestResult(doc, created=True)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            doc = self._docs.pop(doc_id, None)
            if doc is None:
                return False
            del self._by_hash[doc.content_hash]
            ids = {cid for cid, c in self._chunks.items() if c.doc_id == doc_id}
            for cid in ids:
                del self._chunks[cid]
            self._vectors.remove(ids)
            self._bm25.remove(ids)
            return True

    @staticmethod
    def _make_chunk(doc_id: str, position: int, piece: TextChunk) -> Chunk:
        return Chunk(
            id=f"{doc_id}:{position}",
            doc_id=doc_id,
            position=position,
            text=piece.text,
            heading=piece.heading,
            flagged=looks_like_injection(piece.text),
        )

    # ----- persistence -----
    def save(self, directory: Path) -> None:
        with self._lock:
            directory.mkdir(parents=True, exist_ok=True)
            ids, matrix = self._vectors.state()
            manifest = {"format": FORMAT_VERSION, "embedder": self.embedder.name}
            docs = [d.model_dump(mode="json") for d in self._docs.values()]
            chunks = "\n".join(self._chunks[cid].model_dump_json() for cid in ids)
            _atomic_write(directory / "documents.json", json.dumps(docs, indent=1).encode())
            _atomic_write(directory / "chunks.jsonl", chunks.encode())
            _atomic_write(directory / "vectors.npy", _npy_bytes(matrix))
            # Manifest last: its presence marks a complete save.
            _atomic_write(directory / "manifest.json", json.dumps(manifest).encode())

    @classmethod
    def load(
        cls,
        directory: Path,
        embedder: Embedder,
        *,
        chunk_max_chars: int = 700,
        chunk_overlap: int = 1,
    ) -> DocumentStore:
        store = cls(embedder, chunk_max_chars=chunk_max_chars, chunk_overlap=chunk_overlap)
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            return store
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != FORMAT_VERSION:
            raise IndexMismatchError(f"unsupported index format {manifest.get('format')}")
        if manifest.get("embedder") != embedder.name:
            raise IndexMismatchError(
                f"index was built with {manifest.get('embedder')!r} but the configured "
                f"embedder is {embedder.name!r}; re-ingest your documents"
            )
        docs = [
            Document.model_validate(d)
            for d in json.loads((directory / "documents.json").read_text())
        ]
        lines = (directory / "chunks.jsonl").read_text().splitlines()
        chunks = [Chunk.model_validate_json(line) for line in lines if line.strip()]
        matrix = np.load(directory / "vectors.npy").astype(np.float32)
        if matrix.shape[0] != len(chunks):
            raise IndexMismatchError("vectors and chunks are out of sync")

        store._vectors = VectorIndex.from_state([c.id for c in chunks], matrix)
        for chunk in chunks:
            store._chunks[chunk.id] = chunk
            store._bm25.add(chunk.id, tokenize(_embed_text(chunk)))
        for doc in docs:
            store._docs[doc.id] = doc
            store._by_hash[doc.content_hash] = doc.id
        return store


def _embed_text(chunk: Chunk) -> str:
    return f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text


def _npy_bytes(matrix: Matrix) -> bytes:
    import io

    buf = io.BytesIO()
    np.save(buf, matrix, allow_pickle=False)
    return buf.getvalue()


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

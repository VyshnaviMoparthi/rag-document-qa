from __future__ import annotations

from itertools import pairwise

import pytest

from docqa.ingestion import UnsupportedFileError, chunk_text, load_bytes, split_sections
from docqa.text import clean_text, split_sentences, tokenize

DOC = """# Title

Intro sentence one. Intro sentence two.

## Section A

Alpha fact one. Alpha fact two. Alpha fact three.

## Section B

Beta fact.
"""


def test_sections_follow_headings() -> None:
    sections = split_sections(DOC)
    assert [s.heading for s in sections] == ["Title", "Section A", "Section B"]
    assert sections[2].body == "Beta fact."


def test_chunks_never_cross_sections() -> None:
    chunks = chunk_text(DOC, max_chars=1000)
    assert [c.heading for c in chunks] == ["Title", "Section A", "Section B"]
    assert all("Beta" not in c.text for c in chunks if c.heading == "Section A")


def test_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_text(text, max_chars=120, overlap=1)
    assert len(chunks) > 3
    assert all(len(c.text) <= 120 for c in chunks)
    for prev, nxt in pairwise(chunks):
        last_sentence = split_sentences(prev.text)[-1]
        assert nxt.text.startswith(last_sentence)  # one sentence of overlap


def test_very_long_sentence_is_hard_split() -> None:
    chunks = chunk_text("word " * 500, max_chars=100, overlap=0)
    assert all(len(c.text) <= 100 for c in chunks)
    assert sum(len(c.text.split()) for c in chunks) == 500


@pytest.mark.parametrize(
    ("kwargs", "message"), [({"max_chars": 10}, "max_chars"), ({"overlap": -1}, "overlap")]
)
def test_chunk_args_validated(kwargs: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_text(DOC, **kwargs)


def test_load_markdown_uses_h1_as_title() -> None:
    loaded = load_bytes(DOC.encode(), "notes.md")
    assert loaded.title == "Title"
    assert loaded.source == "notes.md"


def test_load_text_falls_back_to_filename_title() -> None:
    loaded = load_bytes(b"just text", "team_handbook-v2.txt")
    assert loaded.title == "Team Handbook V2"


def test_load_rejects_bad_files() -> None:
    with pytest.raises(UnsupportedFileError, match="unsupported"):
        load_bytes(b"x", "image.png")
    with pytest.raises(UnsupportedFileError, match="no extractable text"):
        load_bytes(b"   \n\n ", "empty.txt")


def test_load_pdf() -> None:
    pypdf = pytest.importorskip("pypdf")
    import io

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    with pytest.raises(UnsupportedFileError, match="no extractable text"):
        load_bytes(buf.getvalue(), "blank.pdf")


def test_text_helpers() -> None:
    assert tokenize("The Forklift's speed-limit is 5 MPH!") == [
        "forklift's",
        "speed-limit",
        "5",
        "mph",
    ]
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert clean_text("a\r\n\n\n\n b   c\x00") == "a\n\nb c"

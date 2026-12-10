from __future__ import annotations

from pathlib import Path

import pytest

from conftest import CORPUS, EVAL_CASES
from docqa.cli import main
from docqa.config import Settings


def test_settings_from_env() -> None:
    s = Settings.from_env(
        {"DOCQA_TOP_K": "3", "DOCQA_API_KEYS": "a, b,", "DOCQA_DATA_DIR": "/tmp/x"}
    )
    assert (s.top_k, s.api_keys, s.data_dir) == (3, ["a", "b"], Path("/tmp/x"))


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings(generator="openai")
    with pytest.raises(ValueError, match="candidate_k"):
        Settings(top_k=10, candidate_k=5)
    assert Settings.from_env({"DOCQA_EMBEDDER": "openai", "OPENAI_API_KEY": "sk"}).embedder


def test_cli_ingest_ask_and_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DOCQA_DATA_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCQA_LOG_LEVEL", "WARNING")

    assert main(["ask", "anything"]) == 1  # empty index
    assert main(["ingest", str(CORPUS)]) == 0
    assert "5 new document(s)" in capsys.readouterr().out
    assert main(["ingest", str(CORPUS)]) == 0
    assert "0 new document(s)" in capsys.readouterr().out

    assert main(["ask", "What is the forklift speed limit?"]) == 0
    out = capsys.readouterr().out
    assert "5 miles per hour" in out and "Warehouse Safety Handbook" in out

    assert main(["eval", str(EVAL_CASES), "--min-hit-rate", "0.9"]) == 0
    assert main(["eval", str(EVAL_CASES), "--min-hit-rate", "1.1"]) == 2
    assert "quality gate FAILED" in capsys.readouterr().err


def test_cli_ingest_with_nothing_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCQA_DATA_DIR", str(tmp_path / "idx"))
    (tmp_path / "pic.png").write_bytes(b"x")
    assert main(["ingest", str(tmp_path / "pic.png")]) == 1

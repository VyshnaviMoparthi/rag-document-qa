from __future__ import annotations

from pathlib import Path

import pytest

from docqa.config import Settings
from docqa.ingestion import iter_paths, load_path
from docqa.service import RagService

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
EVAL_CASES = ROOT / "data" / "eval" / "questions.jsonl"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(environment="test", log_level="WARNING", data_dir=tmp_path / "index")


@pytest.fixture
def service(settings: Settings) -> RagService:
    svc = RagService.from_settings(settings)
    for path in iter_paths([CORPUS]):
        loaded = load_path(path)
        svc.store.add(title=loaded.title, text=loaded.text, source=loaded.source)
    return svc

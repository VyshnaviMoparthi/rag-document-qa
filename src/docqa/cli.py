"""Command line interface.

docqa ingest data/corpus            index files or folders
docqa ask "How long is express?"    ask one question
docqa eval data/eval/questions.jsonl --min-hit-rate 0.9
docqa serve                         start the HTTP API
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from docqa.config import Settings
from docqa.evaluation import evaluate, load_cases
from docqa.ingestion import UnsupportedFileError, iter_paths, load_path
from docqa.logging_config import configure_logging
from docqa.service import RagService

GATES = ("hit_rate", "mrr", "keyword_coverage", "citation_precision", "refusal_accuracy")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    configure_logging(args.log_level or settings.log_level)
    handler = {"ingest": _ingest, "ask": _ask, "eval": _eval, "serve": _serve}[args.cmd]
    return handler(args, settings)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docqa", description=__doc__.splitlines()[0])
    parser.add_argument("--log-level", default=None, help="override DOCQA_LOG_LEVEL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ingest = sub.add_parser("ingest", help="index files or folders (.md, .txt, .pdf)")
    ingest.add_argument("paths", nargs="+", type=Path)

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=None)
    ask.add_argument("--json", action="store_true", help="print the full answer as JSON")

    ev = sub.add_parser("eval", help="run the evaluation set and enforce quality gates")
    ev.add_argument("cases", type=Path)
    ev.add_argument("--corpus", type=Path, default=None, help="ingest this folder first")
    ev.add_argument("--top-k", type=int, default=None)
    ev.add_argument("--verbose", action="store_true", help="print every case")
    for gate in GATES:
        ev.add_argument(f"--min-{gate.replace('_', '-')}", type=float, default=0.0)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    return parser


def _ingest(args: argparse.Namespace, settings: Settings) -> int:
    service = RagService.from_settings(settings)
    files = iter_paths(args.paths)
    if not files:
        print("no supported files found", file=sys.stderr)
        return 1
    added = 0
    for path in files:
        try:
            loaded = load_path(path)
        except UnsupportedFileError as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        result = service.store.add(title=loaded.title, text=loaded.text, source=loaded.source)
        added += result.created
        status = "added" if result.created else "unchanged"
        print(f"{status:9} {result.document.id}  {result.document.n_chunks:3} chunks  {path}")
    service.store.save(settings.data_dir)
    print(
        f"{added} new document(s); {service.store.n_chunks} chunks indexed in {settings.data_dir}"
    )
    return 0


def _ask(args: argparse.Namespace, settings: Settings) -> int:
    service = RagService.from_settings(settings)
    if service.store.n_chunks == 0:
        print("index is empty; run `docqa ingest <folder>` first", file=sys.stderr)
        return 1
    answer = service.ask(args.question, top_k=args.top_k)
    if args.json:
        print(answer.model_dump_json(indent=2))
        return 0
    print(answer.answer)
    for c in answer.citations:
        where = f"{c.title} › {c.heading}" if c.heading else c.title
        print(f"  [{c.marker}] {where}")
    return 0


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    service = RagService.from_settings(settings)
    if args.corpus:
        for path in iter_paths([args.corpus]):
            loaded = load_path(path)
            service.store.add(title=loaded.title, text=loaded.text, source=loaded.source)
    report = evaluate(service, load_cases(args.cases), top_k=args.top_k)

    if args.verbose:
        for case in report.cases:
            mark = "ok " if case.correct_refusal and (case.hit or not case.answerable) else "BAD"
            print(
                f"{mark} rr={case.reciprocal_rank:.2f} kw={case.keyword_coverage:.2f} "
                f"refused={case.refused!s:5}  {case.question}"
            )
    summary = report.model_dump(exclude={"cases"})
    print(json.dumps(summary, indent=2))

    thresholds = {g: getattr(args, f"min_{g}") for g in GATES if getattr(args, f"min_{g}") > 0}
    if failures := report.failures(thresholds):
        print("quality gate FAILED: " + "; ".join(failures), file=sys.stderr)
        return 2
    return 0


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from docqa.api import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

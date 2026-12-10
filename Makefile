.PHONY: install lint format typecheck test eval check run docker

install:
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

test:
	pytest --cov --cov-report=term-missing

eval:
	DOCQA_DATA_DIR=$$(mktemp -d) docqa eval data/eval/questions.jsonl --corpus data/corpus --verbose \
		--min-hit-rate 0.95 --min-mrr 0.9 --min-keyword-coverage 0.9 \
		--min-citation-precision 0.9 --min-refusal-accuracy 0.95

check: lint typecheck test eval

run:
	docqa ingest data/corpus
	docqa serve

docker:
	docker compose up --build

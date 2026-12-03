.PHONY: install lint fmt test eval ingest run up down logs

install:
	pip install -e ".[dev]"

lint:
	ruff check .
	mypy app ingest evals

fmt:
	ruff check --fix .
	ruff format .

test:
	pytest

eval:
	python -m evals.runner

ingest:
	python -m ingest.cli --source fixtures

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port $${PORT:-8000}

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f app

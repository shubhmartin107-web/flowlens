.PHONY: install dev test lint clean run docker-up docker-down demo

install:
	pip install -e ".[dev]"

dev:
	pip install -e ".[dev,memora]"

test:
	pytest tests/ -v --cov=flowlens --cov-report=term-missing

lint:
	ruff check flowlens/ tests/ examples/
	ruff format --check flowlens/ tests/ examples/

format:
	ruff format flowlens/ tests/ examples/

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache __pycache__
	find . -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete

run:
	flowlens dashboard

docker-up:
	docker compose up --build

docker-down:
	docker compose down

demo:
	python demo/scenarios/debugging_failing_multiagent.py

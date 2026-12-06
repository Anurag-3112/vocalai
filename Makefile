.PHONY: setup lint typecheck test run bench eval

setup:
	uv sync --frozen

lint:
	uv run ruff check src tests benchmarks

typecheck:
	uv run mypy --strict src tests benchmarks

test:
	uv run pytest

run:
	mkdir -p reports
	docker build -t vocalai:latest .
	docker run --rm \
		-e GEMINI_API_KEY \
		-e GEMINI_MODEL \
		-e DEMO_LLM_CALLS \
		-e DEMO_DEADLINE_SECONDS \
		-v "$(CURDIR)/reports:/app/reports" \
		vocalai:latest \
		python -m vocalai.demo

bench:
	uv run python benchmarks/run_bench.py

eval:
	uv run python -m vocalai.eval

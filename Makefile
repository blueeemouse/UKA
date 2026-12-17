.PHONY: setup test run-single matrix report clean help

help:
	@echo "Targets:"
	@echo "  setup       - install deps + init submodules + copy .env"
	@echo "  test        - run unit + integration smoke tests"
	@echo "  run-single  - run a single experiment (CONFIG=path/to.yaml)"
	@echo "  matrix      - run method x dataset matrix"
	@echo "  report      - aggregate metrics into comparison table"
	@echo "  clean       - clean caches (keeps data/ and results/)"

setup:
	uv venv && uv pip install -e ".[dev]"
	git submodule update --init --recursive
	cp -n .env.example .env || true

test:
	pytest tests/unit -q
	pytest tests/integration -q -m "not slow"

run-single:
	python -m ragbench.cli run --config $(CONFIG)

matrix:
	bash scripts/run_matrix.sh configs/experiments/baseline_grid.yaml

report:
	python scripts/aggregate_results.py --since 2026-05-01
	python scripts/render_report.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	rm -rf .mypy_cache build dist *.egg-info

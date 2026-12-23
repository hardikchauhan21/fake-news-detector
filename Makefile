.PHONY: install data evaluate train serve test lint
install:
	pip install -e ".[dev]"
data:
	fakenews download
evaluate:
	fakenews evaluate && python scripts/plot_report.py
train:
	fakenews train
serve:
	fakenews serve
test:
	pytest --cov=fakenews
lint:
	ruff check . && ruff format --check .

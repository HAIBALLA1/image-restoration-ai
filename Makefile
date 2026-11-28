.PHONY: check test smoke build

check:
	ruff check .
	ruff format --check .

test:
	pytest --cov=image_restoration --cov-report=term-missing

smoke:
	pytest -m smoke

build:
	python -m build

.PHONY: install dev test lint clean build publish

install:
	pip install -e .

dev:
	pip install -e ".[dev,onnx]"

test:
	pytest -v --tb=short

lint:
	ruff check .

format:
	ruff format .

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +

build: clean
	python -m build

publish: build
	twine upload dist/*

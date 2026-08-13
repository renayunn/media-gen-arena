.PHONY: install demo test lint clean

install:
	pip install -e ".[all]"

# Full pipeline, offline, no API key required.
demo:
	arena demo

test:
	pytest -q

lint:
	ruff check arena tests

clean:
	rm -rf runs studies results .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +

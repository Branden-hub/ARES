.PHONY: install lint test format check coverage docs serve-docs clean

install:
	poetry install --with dev,docs

lint:
	poetry run pre-commit run --all-files

format:
	poetry run ruff --fix .
	poetry run black .
	poetry run isort .

check: lint test

test:
	poetry run pytest

coverage:
	poetry run pytest --cov=ares --cov-report=term-missing

docs:
	poetry run sphinx-build -b html docs docs/_build/html

serve-docs:
	python -m http.server --directory docs/_build/html 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache docs/_build coverage.xml .coverage
	rm -rf .tox
	rm -rf **/__pycache__

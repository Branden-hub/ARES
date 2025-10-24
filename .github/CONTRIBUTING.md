# Contributing to ARES

Thank you for considering a contribution to **ARES -- Adaptive Resonant Solver**. This document outlines how to get started, the project workflow, and best practices so that we can collaborate effectively.

## Code of conduct

By participating in this project you agree to uphold the [Code of Conduct](./CODE_OF_CONDUCT.md).

## Getting started

1. **Set up Poetry**

  ```bash
  pip install poetry
  poetry install --with dev,docs
  ```

2. **Run the checks**

  ```bash
  poetry run pre-commit install
  poetry run pre-commit run --all-files
  poetry run pytest
  ```

3. **Start developing**

  - Create a feature branch from `main`.
  - Keep commits focused and descriptive.

## Development workflow

- Open an issue to discuss significant changes before starting work.
- Ensure new features include tests and documentation updates.
- Keep pull requests scoped and reference related issues.
- Update `CHANGELOG.md` with a short summary of the change.

## Coding standards

- Follow the formatting rules enforced by `black`, `isort`, and `ruff` via pre-commit hooks.
- Type hints are required for new functions. `mypy` is run as part of CI.
- Maintain high test coverage; run `pytest --cov` locally when possible.

## Commit and PR guidelines

- Write clear commit messages using the present tense, e.g. `Add cache invalidation for skill registry`.
- Fill out the pull request template with testing details.
- Ensure CI passes before requesting a review.

## Need help?

If you have questions reach out via GitHub Discussions.

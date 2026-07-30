.PHONY: install format lint typecheck test check

LINT_PATHS = wurun.py test_wurun.py scripts/update_version.py

install:
	pip install -e ".[dev,dataframe]"

format:
	black $(LINT_PATHS)
	isort $(LINT_PATHS)

lint:
	black --check --diff $(LINT_PATHS)
	isort --check-only --diff $(LINT_PATHS)
	flake8 $(LINT_PATHS) --max-line-length=120 --ignore=E203,W503

typecheck:
	mypy wurun.py --ignore-missing-imports

test:
	pytest test_wurun.py -v

# Mirrors the CI jobs - run this before pushing.
check: lint typecheck test
	@echo "All checks passed!"

.PHONY: install run debug clean lint

install:
	uv sync

run:
	uv run python -B -m src

debug:
	uv run python -B -m pdb -m src

clean:
	find src llm_sdk -depth -type f -name '*.py[co]' -delete
	find src llm_sdk -depth -type d -name __pycache__ -empty -delete
	if [ -d .mypy_cache ]; then find .mypy_cache -depth -delete; fi

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

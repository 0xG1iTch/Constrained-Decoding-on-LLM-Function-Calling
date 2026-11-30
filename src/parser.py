"""Load and validate project input files."""

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionDefinition, Prompt


ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_entries(path: str | Path, model: type[ModelT]) -> list[ModelT]:
    """Read a JSON array and validate every entry with the supplied model."""
    try:
        with Path(path).open(encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON array")

    entries: list[ModelT] = []
    for index, item in enumerate(data, start=1):
        try:
            entries.append(model.model_validate(item))
        except ValidationError as exc:
            raise ValueError(f"{path}: invalid entry {index}: {exc}") from exc
    return entries


def load_prompts(path: str | Path) -> list[Prompt]:
    """Load and validate test prompts from a JSON file."""
    return _load_entries(path, Prompt)


def load_function_definitions(path: str | Path) -> list[FunctionDefinition]:
    """Load functions and ensure that each function name is unique."""
    definitions = _load_entries(path, FunctionDefinition)
    seen: set[str] = set()
    for definition in definitions:
        if definition.name in seen:
            raise ValueError(
                f"{path}: duplicate function name {definition.name!r}"
            )
        seen.add(definition.name)
    return definitions

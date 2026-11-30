"""Pydantic models for input definitions and generated calls."""

from math import isfinite
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


PARAMETER_TYPES = {
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
}
TYPE_ALIASES = {"bool": "boolean", "int": "integer", "float": "number"}


class Prompt(BaseModel):
    """A natural-language test prompt."""

    model_config = ConfigDict(strict=True)

    prompt: str


class ParamType(BaseModel):
    """The declared type of a function parameter or return value."""

    model_config = ConfigDict(strict=True)

    type: str = Field(min_length=1)

    @field_validator("type")
    @classmethod
    def normalize_type(cls, value: str) -> str:
        """Normalize type spelling and common aliases."""
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("type must not be blank")
        return TYPE_ALIASES.get(normalized, normalized)


class FunctionDefinition(BaseModel):
    """A callable function's name, description, and parameter schema."""

    model_config = ConfigDict(strict=True)

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, ParamType] = Field(default_factory=dict)
    returns: ParamType

    @field_validator("parameters")
    @classmethod
    def validate_parameter_types(
        cls, parameters: dict[str, ParamType]
    ) -> dict[str, ParamType]:
        """Check that every parameter type is supported by the decoder."""
        for name, parameter in parameters.items():
            if parameter.type not in PARAMETER_TYPES:
                raise ValueError(
                    f"unsupported parameter type {parameter.type!r} "
                    f"for {name!r}"
                )
        return parameters


class FunctionCallResult(BaseModel):
    """The required output for a single prompt."""

    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str
    name: str
    parameters: dict[str, Any]

    def validate_arguments(self, definition: FunctionDefinition) -> None:
        """Check the exact set of arguments and their declared JSON types."""
        expected = definition.parameters.keys()
        actual = self.parameters.keys()
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"arguments for {self.name!r} do not match its schema "
                f"(missing: {missing}, extra: {extra})"
            )
        for name, parameter in definition.parameters.items():
            value = self.parameters[name]
            if type(value) not in PARAMETER_TYPES[parameter.type]:
                raise ValueError(
                    f"{self.name!r} argument {name!r} must be {parameter.type}"
                )
            if isinstance(value, float) and not isfinite(value):
                raise ValueError(
                    f"{self.name!r} argument {name!r} must be finite"
                )

"""JSON Schema conversion. Needs Apple's SDK installed, but not the model."""

from typing import List, Optional

import pytest
from pydantic import BaseModel, Field

from langchain_apple_foundation_models._schema import (
    UnsupportedSchemaError,
    to_generation_schema,
)


class Address(BaseModel):
    city: str


class Person(BaseModel):
    name: str = Field(description="full name")
    age: int = Field(gt=0, le=120)
    home: Address
    past: List[Address]
    nickname: Optional[str] = None


def test_nested_pydantic_model():
    out = to_generation_schema(Person.model_json_schema()).to_dict()
    assert out["x-order"] == ["name", "age", "home", "past", "nickname"]
    assert out["required"] == ["name", "age", "home", "past"]
    assert out["properties"]["name"]["description"] == "full name"
    assert (out["properties"]["age"]["minimum"], out["properties"]["age"]["maximum"]) == (1, 120)
    assert "Address" in out["$defs"]


def test_string_enum():
    schema = {"type": "object", "properties": {"c": {"type": "string", "enum": ["a", "b"]}}}
    assert to_generation_schema(schema).to_dict()["properties"]["c"]["enum"] == ["a", "b"]


@pytest.mark.parametrize(
    "prop",
    [
        {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"type": "integer", "enum": [1, 2]},
    ],
)
def test_unsupported_schemas_are_refused(prop):
    with pytest.raises(UnsupportedSchemaError):
        to_generation_schema({"type": "object", "properties": {"x": prop}, "required": ["x"]})

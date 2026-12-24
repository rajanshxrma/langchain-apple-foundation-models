"""Convert JSON Schema (what LangChain hands a provider) into Apple's GenerationSchema."""

from __future__ import annotations

from typing import Any, List, Optional

import apple_fm_sdk as fm
from apple_fm_sdk.generation_property import Property

_PRIMITIVES = {"string": str, "integer": int, "number": float, "boolean": bool}


class UnsupportedSchemaError(ValueError):
    """The JSON Schema uses a construct guided generation cannot express."""


def to_generation_schema(schema: dict[str, Any], name: Optional[str] = None) -> fm.GenerationSchema:
    """Build a GenerationSchema from an object-typed JSON Schema."""
    return _Converter(schema).build(name or schema.get("title") or "Response")


class _Converter:
    def __init__(self, root: dict[str, Any]) -> None:
        self._root = root
        self._defs = {**root.get("definitions", {}), **root.get("$defs", {})}
        self._nested: dict[str, Optional[fm.GenerationSchema]] = {}

    def build(self, name: str) -> fm.GenerationSchema:
        name = _identifier(name)
        self._nested[name] = None  # reserve the root name so a nested type cannot take it
        properties = self._properties(self._root, name)
        nested = [s for s in self._nested.values() if s is not None]
        return fm.GenerationSchema(
            type_class=type(name, (), {}),
            description=self._root.get("description"),
            properties=properties,
            dynamic_nested_types=nested,
        )

    def _properties(self, schema: dict[str, Any], owner: str) -> List[Property]:
        required = set(schema.get("required", ()))
        out = []
        for prop_name, prop in schema.get("properties", {}).items():
            resolved, nullable = self._resolve(prop)
            python_type, guides = self._type(resolved, f"{owner}_{prop_name}")
            if nullable or prop_name not in required:
                python_type = Optional[python_type]
            description = prop.get("description") or resolved.get("description")
            out.append(Property(prop_name, python_type, description, guides))
        return out

    def _resolve(self, schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Follow $ref / single-item allOf and strip `| null`. Returns (schema, nullable)."""
        nullable = False
        while True:
            if "$ref" in schema:
                key = schema["$ref"].rsplit("/", 1)[-1]
                schema = {"title": key, **self._defs[key]}
            elif len(schema.get("allOf", ())) == 1:
                schema = schema["allOf"][0]
            elif options := schema.get("anyOf") or schema.get("oneOf"):
                non_null = [o for o in options if o.get("type") != "null"]
                nullable = nullable or len(non_null) < len(options)
                if len(non_null) != 1:
                    raise UnsupportedSchemaError(
                        "Apple's guided generation has no union type; "
                        f"cannot express {schema!r}"
                    )
                schema = non_null[0]
            else:
                return schema, nullable

    def _type(self, schema: dict[str, Any], path: str) -> tuple[Any, list]:
        kind = schema.get("type")
        if values := schema.get("enum") or ([schema["const"]] if "const" in schema else None):
            if not all(isinstance(v, str) for v in values):
                raise UnsupportedSchemaError(f"Only string enums are supported, got {values!r}")
            return str, [fm.GenerationGuide.anyOf(list(values))]
        if kind in _PRIMITIVES:
            return _PRIMITIVES[kind], _bounds(schema) if kind in ("integer", "number") else []
        if kind == "array":
            item, _ = self._resolve(schema.get("items") or {"type": "string"})
            item_type, item_guides = self._type(item, f"{path}_item")
            guides = [fm.GenerationGuide.element(g) for g in item_guides]
            if "minItems" in schema:
                guides.append(fm.GenerationGuide.min_items(schema["minItems"]))
            if "maxItems" in schema:
                guides.append(fm.GenerationGuide.max_items(schema["maxItems"]))
            return List[item_type], guides
        if kind == "object" and schema.get("properties"):
            return self._object(schema, path), []
        if kind is None and not schema.get("properties"):
            return str, []  # an untyped field (e.g. `Any`): text is the only honest target
        raise UnsupportedSchemaError(f"Cannot express {schema!r} as an Apple generation schema")

    def _object(self, schema: dict[str, Any], path: str) -> type:
        name = _identifier(schema.get("title") or path)
        if name not in self._nested:
            self._nested[name] = None  # placeholder first, so recursive types terminate
            self._nested[name] = fm.GenerationSchema(
                type_class=type(name, (), {}),
                description=schema.get("description"),
                properties=self._properties(schema, name),
            )
        return type(name, (), {})


def _bounds(schema: dict[str, Any]) -> list:
    low, high = schema.get("minimum"), schema.get("maximum")
    if schema["type"] == "integer":
        # Apple's guides are inclusive, so an exclusive integer bound moves by one.
        if "exclusiveMinimum" in schema:
            low = schema["exclusiveMinimum"] + 1
        if "exclusiveMaximum" in schema:
            high = schema["exclusiveMaximum"] - 1
    if low is not None and high is not None:
        return [fm.GenerationGuide.range((low, high))]
    if low is not None:
        return [fm.GenerationGuide.minimum(low)]
    if high is not None:
        return [fm.GenerationGuide.maximum(high)]
    return []


def _identifier(name: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)

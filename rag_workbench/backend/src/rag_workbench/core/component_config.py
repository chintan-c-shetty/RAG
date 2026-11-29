"""Settings models for components, and the `config_schema` the catalog shows.

Each registered component declares its settings once, as a Pydantic model:

    class Config(ComponentConfig):
        batch_size: int = Field(32, ge=1, le=512, description="Chunks per batch.")

That one model is used to (1) build the catalog's `config_schema`,
(2) validate what a user sends when creating a KB, and (3) configure the
component when it is built.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict
from pydantic_core import PydanticUndefined

# JSON-schema keywords copied into config_schema when present.
_CONSTRAINTS = (
    "enum",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
)


class ComponentConfig(BaseModel):
    """Base for component settings; unknown settings are rejected."""

    model_config = ConfigDict(extra="forbid")


def secret(description: str) -> dict[str, Any]:
    """Field kwargs for a secret setting (shown masked in the UI)."""
    return {"description": description, "json_schema_extra": {"secret": True}}


def config_schema(model: type[BaseModel]) -> dict[str, dict[str, Any]]:
    """Describe every setting of `model` in a flat, UI-friendly form.

    Example:
        {"batch_size": {"type": "integer", "default": 32, "minimum": 1,
                        "maximum": 512, "required": false, "nullable": false,
                        "description": "Chunks per batch."}}
    """
    json_schema = model.model_json_schema()
    properties = json_schema.get("properties", {})
    required = set(json_schema.get("required", []))

    schema: dict[str, dict[str, Any]] = {}
    for name, field in model.model_fields.items():
        prop = properties.get(name, {})

        # Optional[X] shows up as anyOf [X, null].
        nullable = False
        base = prop
        if "anyOf" in prop:
            variants = [v for v in prop["anyOf"] if v.get("type") != "null"]
            nullable = len(variants) < len(prop["anyOf"])
            base = variants[0] if len(variants) == 1 else {}

        entry: dict[str, Any] = {"type": base.get("type", "string")}
        entry.update({k: base[k] for k in _CONSTRAINTS if k in base})

        default = field.get_default(call_default_factory=True)
        if default is not PydanticUndefined:
            entry["default"] = default
        entry["required"] = name in required
        entry["nullable"] = nullable
        if field.description:
            entry["description"] = field.description
        if isinstance(field.json_schema_extra, dict) and field.json_schema_extra.get("secret"):
            entry["secret"] = True

        schema[name] = entry
    return schema

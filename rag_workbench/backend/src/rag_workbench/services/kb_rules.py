"""Rules that depend on more than one component, e.g. "chunk size must fit the embedder".

A splitter's own Config only knows its general limits. The real limit depends
on the KB's embedder: a chunk longer than the embedder's max_tokens is silently
cut off when embedded. This module computes the limits for one
(splitter, embedder) pair. The suggestion API shows them and KB creation
enforces them, so the two can never disagree.
"""

from typing import Any

from pydantic import ValidationError

from ..core.component_config import config_schema

# Tokens the model adds itself (e.g. [CLS] and [SEP]); a chunk may not use them.
SPECIAL_TOKENS = 2
# Rough characters per token for English text, kept low on purpose so that a
# chunk measured in characters still fits the model on dense text.
CHARS_PER_TOKEN = 3
# Overlap may be at most this share of the chunk, so every chunk adds new text.
MAX_OVERLAP_RATIO = 0.5


class KBRuleError(ValueError):
    """A choice that is valid on its own but not with the other choices.

    `errors` uses the same shape as FastAPI validation errors:
    [{"loc": [...], "msg": "..."}].
    """

    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__("; ".join(e["msg"] for e in errors))
        self.errors = errors


def chunk_size_max(splitter_cls: type, embedder_cls: type) -> int:
    """Largest chunk_size this splitter may use with this embedder."""
    general_max = config_schema(splitter_cls.Config)["chunk_size"].get("maximum")
    if embedder_cls.max_tokens is None:
        return general_max
    usable_tokens = embedder_cls.max_tokens - SPECIAL_TOKENS
    limit = usable_tokens if splitter_cls.unit == "tokens" else usable_tokens * CHARS_PER_TOKEN
    return min(limit, general_max) if general_max else limit


def splitter_schema(splitter_cls: type, embedder_cls: type | None = None) -> dict[str, dict[str, Any]]:
    """The splitter's config_schema, narrowed to what fits the embedder.

    Without an embedder this is the splitter's general schema.
    """
    schema = config_schema(splitter_cls.Config)
    if embedder_cls is None:
        return schema

    size = dict(schema["chunk_size"])
    size["maximum"] = chunk_size_max(splitter_cls, embedder_cls)
    size["default"] = min(size["default"], size["maximum"])
    size["description"] += f" Limited by {embedder_cls.display_name or embedder_cls.name} ({embedder_cls.max_tokens} tokens)."
    narrowed = {**schema, "chunk_size": size}

    if "chunk_overlap" in schema:  # the semantic splitter has none
        overlap = dict(schema["chunk_overlap"])
        overlap["maximum"] = int(size["maximum"] * MAX_OVERLAP_RATIO)
        overlap["default"] = min(overlap["default"], int(size["default"] * MAX_OVERLAP_RATIO))
        overlap["description"] = f"Repeated between neighbouring chunks; at most {int(MAX_OVERLAP_RATIO * 100)}% of chunk_size."
        narrowed["chunk_overlap"] = overlap
    return narrowed


def validate_config(component_cls: type, config: dict[str, Any], loc: str) -> dict[str, Any]:
    """Validate one component's settings; return them with every default filled in.

    Raises:
        KBRuleError: Unknown setting, wrong type, or out of range.
    """
    try:
        return component_cls.Config(**config).model_dump()
    except ValidationError as exc:
        raise KBRuleError([
            {"loc": [loc, "config", *map(str, err["loc"])], "msg": err["msg"]} for err in exc.errors()
        ]) from None


def check_splitter_fits_embedder(splitter_cls: type, splitter_config: dict, embedder_cls: type) -> None:
    """Enforce the limits from splitter_schema().

    Raises:
        KBRuleError: Chunk too big for the embedder, overlap too large, or a
            token splitter with an embedder that has no known tokenizer.
    """
    errors = []
    if "tokenizer_name" in splitter_cls.needs and not embedder_cls.tokenizer:
        errors.append({
            "loc": ["splitter", "key"],
            "msg": f"'{splitter_cls.name}' needs an embedder with a known tokenizer; "
                   f"'{embedder_cls.name}' has none. Choose another splitter.",
        })

    size, overlap = splitter_config["chunk_size"], splitter_config.get("chunk_overlap", 0)
    limit = chunk_size_max(splitter_cls, embedder_cls)
    if size > limit:
        errors.append({
            "loc": ["splitter", "config", "chunk_size"],
            "msg": f"chunk_size {size} is too large for '{embedder_cls.name}': at most {limit} {splitter_cls.unit}.",
        })
    if overlap > size * MAX_OVERLAP_RATIO:
        errors.append({
            "loc": ["splitter", "config", "chunk_overlap"],
            "msg": f"chunk_overlap {overlap} is too large: at most {int(MAX_OVERLAP_RATIO * 100)}% of chunk_size ({int(size * MAX_OVERLAP_RATIO)}).",
        })
    if errors:
        raise KBRuleError(errors)

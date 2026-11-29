"""Name -> class registry for every pluggable component.

Adding a component = one class + one decorator line:

    @register("embedder", "bge-small")
    class BgeSmallEmbedder(HuggingFaceEmbedder): ...

Pipelines are then built from plain config (stored in Postgres), never hardcoded:

    build("embedder", "bge-small")
    build("splitter", {"name": "recursive", "params": {"chunk_size": 500}})
    build_pipeline({"embedder": "bge-small", "loader": ["pymupdf"]})
"""

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

KINDS: tuple[str, ...] = (
    "loader",
    "splitter",
    "embedder",
    "vectorstore",
    "llm",
    "query_transform",  # question -> search queries (e.g. multi_query)
    "reranker",         # several ranked lists -> one list (e.g. rrf)
)

# kind -> name -> class
_REGISTRY: dict[str, dict[str, type]] = {kind: {} for kind in KINDS}

# Class attributes shown by describe() when a class defines them.
_INFO_ATTRS = ("provider", "model_name", "dim")

# A component spec in config: "name" or {"name": ..., "params": {...}}.
ComponentSpec = str | Mapping[str, Any]

T = TypeVar("T", bound=type)


class RegistryError(ValueError):
    """Unknown kind/name, duplicate registration, or malformed config."""


def _check_kind(kind: str) -> None:
    if kind not in _REGISTRY:
        raise RegistryError(f"Unknown kind '{kind}'. Kinds: {', '.join(KINDS)}")


def _key(name: str) -> str:
    return name.strip().lower()


def _qualname(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def register(kind: str, name: str) -> Callable[[T], T]:
    """Class decorator: make `cls` buildable as (kind, name). Sets `cls.name`.

    Raises:
        RegistryError: Unknown kind, or the name is taken by a different class.
    """
    _check_kind(kind)
    key = _key(name)

    def decorator(cls: T) -> T:
        existing = _REGISTRY[kind].get(key)
        # Same qualified name = the same module imported again; allow it.
        if existing is not None and _qualname(existing) != _qualname(cls):
            raise RegistryError(
                f"{kind} '{key}' is already registered by {_qualname(existing)}"
            )
        cls.name = key
        _REGISTRY[kind][key] = cls
        return cls

    return decorator


def get(kind: str, name: str) -> type:
    """Return the class registered as (kind, name)."""
    _check_kind(kind)
    cls = _REGISTRY[kind].get(_key(name))
    if cls is None:
        options = ", ".join(sorted(_REGISTRY[kind])) or "(none registered)"
        raise RegistryError(f"Unknown {kind} '{name}'. Available: {options}")
    return cls


def available(kind: str) -> list[str]:
    """Registered names for one kind, sorted."""
    _check_kind(kind)
    return sorted(_REGISTRY[kind])


def describe(kind: str) -> list[dict[str, Any]]:
    """Name, one-line description and known attributes (dim, provider, ...) per class.

    Reads class attributes only; nothing is instantiated, so no models load.
    """
    _check_kind(kind)
    items = []
    for key in sorted(_REGISTRY[kind]):
        cls = _REGISTRY[kind][key]
        doc_lines = (cls.__doc__ or "").strip().splitlines()
        item: dict[str, Any] = {
            "name": key,
            "description": doc_lines[0] if doc_lines else "",
        }
        for attr in _INFO_ATTRS:
            value = getattr(cls, attr, None)
            if value is not None and not callable(value):
                item[attr] = value
        items.append(item)
    return items


def _parse_spec(kind: str, spec: ComponentSpec) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, Mapping):
        if "name" not in spec:
            raise RegistryError(f"{kind} config needs a 'name': {dict(spec)}")
        extra = set(spec) - {"name", "params"}
        if extra:
            raise RegistryError(
                f"{kind} config has unknown keys {sorted(extra)}; "
                "put component options under 'params'"
            )
        return spec["name"], dict(spec.get("params") or {})
    raise RegistryError(f"{kind} config must be a name or a mapping, got {type(spec).__name__}")


def build(kind: str, spec: ComponentSpec, **runtime: Any) -> Any:
    """Instantiate a component from config.

    Args:
        kind: One of KINDS.
        spec: "name" or {"name": ..., "params": {...}} (as stored in Postgres).
        **runtime: Objects known only at run time (e.g. file_path, embedder);
            they override params with the same key.
    """
    name, params = _parse_spec(kind, spec)
    return get(kind, name)(**{**params, **runtime})


def build_pipeline(config: Mapping[str, ComponentSpec | list[ComponentSpec]]) -> dict[str, Any]:
    """Build several components at once; keys are kinds, a list builds many.

    Example:
        build_pipeline({"splitter": "recursive", "loader": ["pymupdf", "pypdf"]})
        -> {"splitter": <RecursiveSplitter>, "loader": [<PyMuPDF...>, <PyPDF...>]}
    """
    built: dict[str, Any] = {}
    for kind, spec in config.items():
        if isinstance(spec, list):
            built[kind] = [build(kind, s) for s in spec]
        else:
            built[kind] = build(kind, spec)
    return built

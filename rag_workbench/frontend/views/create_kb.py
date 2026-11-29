"""Screen 3: create a knowledge base from the catalog's suggestions.

Every dropdown and setting comes from /catalog, so new components appear here
without UI changes. Splitter limits are fetched for the chosen embedder.
"""

import streamlit as st

from rag_ui import api
from rag_ui.common import call, go

OVERLAP_RATIO = 0.5  # server rule: overlap at most 50% of chunk_size


def setting_input(name: str, spec: dict, key: str, overrides: dict | None = None):
    """One widget for one setting of a component's config_schema."""
    spec = {**spec, **(overrides or {})}
    label = name.replace("_", " ").capitalize()
    help_text = spec.get("description")
    default = spec.get("default")

    if "enum" in spec:
        options = ([None] if spec.get("nullable") else []) + list(spec["enum"])
        return st.selectbox(label, options, index=options.index(default) if default in options else 0,
                            format_func=lambda v: "none" if v is None else str(v), key=key, help=help_text)
    if spec["type"] == "boolean":
        return st.checkbox(label, value=bool(default), key=key, help=help_text)
    if spec["type"] in ("integer", "number"):
        cast = int if spec["type"] == "integer" else float
        low, high = spec.get("minimum"), spec.get("maximum")
        value = cast(default if default is not None else (low or 0))
        if low is not None:
            value = max(value, cast(low))
        if high is not None:
            value = min(value, cast(high))
        caption = f"Allowed {low} – {high}" if low is not None and high is not None else None
        return st.number_input(label, min_value=None if low is None else cast(low),
                               max_value=None if high is None else cast(high), value=value,
                               step=cast(1), key=key, help=help_text or caption)
    return st.text_input(label, value=default or "", key=key, help=help_text)


def settings_form(schema: dict, key_prefix: str) -> dict:
    """Widgets for every setting; returns {name: value}."""
    values: dict = {}
    if not schema:
        st.caption("Nothing to configure.")
        return values
    cols = st.columns(2)
    # chunk_size first: overlap / min_chunk_size limits depend on it.
    ordered = sorted(schema.items(), key=lambda item: item[0] != "chunk_size")
    for i, (name, spec) in enumerate(ordered):
        overrides = None
        if name == "chunk_overlap" and "chunk_size" in values:  # follow the chosen chunk size
            limit = int(values["chunk_size"] * OVERLAP_RATIO)
            overrides = {"maximum": limit, "default": min(spec.get("default", 0), limit)}
        if name == "min_chunk_size" and "chunk_size" in values:
            overrides = {"maximum": values["chunk_size"] - 1}
        with cols[i % 2]:
            values[name] = setting_input(name, spec, f"{key_prefix}-{name}", overrides)
    return values


st.title("New knowledge base")
st.caption("Choose how your documents are read, split and embedded. Settings can change until the first sync.")

embedders = call(api.catalog, "embedders")
splitters = call(api.catalog, "splitters")
loaders = call(api.catalog, "loaders", )
vector_dbs = call(api.catalog, "vector-databases")

with st.container(border=True):
    st.subheader("1. Name")
    name = st.text_input("Name", placeholder="e.g. HR Policies", max_chars=200)
    description = st.text_area("Description (optional)", max_chars=2000, height=80)

with st.container(border=True):
    st.subheader("2. Embedding model")
    embedder = st.selectbox(
        "Embedder", embedders, index=0,
        format_func=lambda e: f"{e['display_name']}{'  (default)' if e['is_default'] else ''}",
    )
    st.caption(f"{embedder['description']}  \n"
               f"**{embedder['dimension']}** dimensions · reads up to **{embedder['max_tokens']}** tokens · {embedder['provider']}")
    embedder_detail = call(api.catalog_item, "embedders", embedder["key"])
    embedder_config = settings_form(embedder_detail["config_schema"], f"emb-{embedder['key']}")

with st.container(border=True):
    st.subheader("3. Chunking")
    splitter = st.selectbox(
        "Splitter", splitters, index=0,
        format_func=lambda s: f"{s['display_name']}{'  (default)' if s['is_default'] else ''}",
    )
    st.caption(f"{splitter['description']} · chunk size counts **{splitter['unit']}**")
    splitter_detail = call(api.catalog_item, "splitters", splitter["key"], embedder=embedder["key"])
    # Keys include the embedder, so limits and defaults reset when it changes.
    splitter_config = settings_form(splitter_detail["config_schema"], f"split-{splitter['key']}-{embedder['key']}")

with st.container(border=True):
    st.subheader("4. PDF loader")
    loader = st.selectbox(
        "Loader", loaders, index=0,
        format_func=lambda l: f"{l['display_name']}{'  (default)' if l['is_default'] else ''}",
    )
    st.caption(loader["description"])
    loader_config = settings_form(call(api.catalog_item, "loaders", loader["key"])["config_schema"], f"load-{loader['key']}")

with st.container(border=True):
    st.subheader("5. Vector database")
    vector_db = st.selectbox("Vector database", vector_dbs, index=0, format_func=lambda v: v["display_name"])
    st.caption(f"{vector_db['description']} Hosted by us — nothing to configure.")

if st.button("Create knowledge base", type="primary", icon="✅"):
    if not name.strip():
        st.error("Please give the knowledge base a name.")
        st.stop()
    body = {
        "name": name.strip(),
        "description": description.strip(),
        "embedder": {"key": embedder["key"], "config": embedder_config},
        "splitter": {"key": splitter["key"], "config": splitter_config},
        "loader": {"key": loader["key"], "config": loader_config},
        "vector_db": {"key": vector_db["key"], "config": {}},
    }
    try:
        kb = api.create_kb(body)
    except api.ApiError as exc:
        st.error(f"Could not create the knowledge base:\n\n{exc}")
        st.stop()
    st.toast(f"Created '{kb['name']}'", icon="✅")
    go("kb_detail", kb_id=kb["kb_id"])

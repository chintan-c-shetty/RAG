"""Small helpers shared by the views."""

import streamlit as st

from . import api

STATUS_BADGE = {
    "draft": ":gray-badge[⚪ draft]",
    "processing": ":orange-badge[⏳ processing]",
    "ready": ":green-badge[🟢 ready]",
    "failed": ":red-badge[🔴 failed]",
}
DOC_BADGE = {
    "uploaded": ":gray-badge[waiting for sync]",
    "processing": ":orange-badge[⏳ processing]",
    "indexed": ":green-badge[✅ indexed]",
    "failed": ":red-badge[❌ failed]",
}


def go(page: str, **state) -> None:
    """Switch to another view, passing values through session_state (e.g. kb_id)."""
    st.session_state.update(state)
    st.switch_page(st.session_state["pages"][page])


def call(fn, *args, **kwargs):
    """Run an API call; show its error and stop the page on failure."""
    try:
        return fn(*args, **kwargs)
    except api.ApiError as exc:
        if exc.status == 401:
            st.warning(str(exc))
            st.rerun()
        st.error(str(exc))
        st.stop()


def setup_summary(kb: dict) -> str:
    split = kb["splitter"]
    cfg = split["config"]
    size = f"{cfg.get('chunk_size')}" + (f"/{cfg['chunk_overlap']}" if "chunk_overlap" in cfg else "")
    return f"{kb['embedder']['display_name']} · {split['display_name']} {size} · {kb['loader']['display_name']}"


def current_kb_id() -> str | None:
    return st.session_state.get("kb_id")

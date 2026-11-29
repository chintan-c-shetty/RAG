"""Screen 2: my knowledge bases."""

import streamlit as st

from rag_ui import api
from rag_ui.common import STATUS_BADGE, call, go, setup_summary

head, button = st.columns([4, 1], vertical_alignment="bottom")
head.title("My knowledge bases")
if button.button("New knowledge base", icon="➕", type="primary", use_container_width=True):
    go("create_kb")

kbs = call(api.list_kbs)
if not kbs:
    st.info("No knowledge bases yet. Create one, upload PDFs, sync, and start chatting.")
    st.stop()

for kb in kbs:
    docs = kb["documents"]
    with st.container(border=True):
        left, right = st.columns([4, 2], vertical_alignment="center")
        with left:
            st.markdown(f"### {kb['name']} &nbsp; {STATUS_BADGE.get(kb['status'], kb['status'])}")
            if kb["description"]:
                st.caption(kb["description"])
            counts = f"{docs['total']} document(s) · {docs['indexed']} indexed"
            if docs["uploaded"]:
                counts += f" · {docs['uploaded']} waiting for sync"
            if docs["failed"]:
                counts += f" · {docs['failed']} failed"
            st.write(counts)
            st.caption(setup_summary(kb))
        with right:
            if st.button("Open", key=f"open-{kb['kb_id']}", icon="📄", use_container_width=True):
                go("kb_detail", kb_id=kb["kb_id"])
            if st.button("Chat", key=f"chat-{kb['kb_id']}", icon="💬", use_container_width=True,
                         disabled=docs["indexed"] == 0, help=None if docs["indexed"] else "Sync documents first"):
                go("chat", kb_id=kb["kb_id"], conversation_id=None)

"""Screen 5: chat with a knowledge base; answers show their top citations."""

import streamlit as st

from rag_ui import api
from rag_ui.common import call, go

kbs = [kb for kb in call(api.list_kbs) if kb["documents"]["indexed"]]
if not kbs:
    st.info("No knowledge base has indexed documents yet. Upload PDFs and run a sync first.")
    if st.button("My knowledge bases"):
        go("kbs")
    st.stop()

by_id = {kb["kb_id"]: kb for kb in kbs}
if st.session_state.get("kb_id") not in by_id:
    st.session_state["kb_id"] = kbs[0]["kb_id"]
    st.session_state["conversation_id"] = None


def on_kb_change():
    st.session_state["kb_id"] = st.session_state["chat_kb"]
    st.session_state["conversation_id"] = None


# ---------- sidebar: KB + conversations ----------
with st.sidebar:
    st.selectbox("Knowledge base", list(by_id), index=list(by_id).index(st.session_state["kb_id"]),
                 format_func=lambda i: by_id[i]["name"], key="chat_kb", on_change=on_kb_change)
    kb_id = st.session_state["kb_id"]
    if st.button("New chat", icon="➕", use_container_width=True):
        st.session_state["conversation_id"] = None
        st.rerun()
    conversations = call(api.list_conversations, kb_id)
    if conversations:
        st.caption("Conversations")
    for conv in conversations:
        selected = conv["conversation_id"] == st.session_state.get("conversation_id")
        if st.button(conv["title"], key=f"conv-{conv['conversation_id']}", use_container_width=True,
                     type="primary" if selected else "secondary"):
            st.session_state["conversation_id"] = conv["conversation_id"]
            st.rerun()

kb = by_id[kb_id]
conversation_id = st.session_state.get("conversation_id")


# ---------- rendering ----------
def render_answer(message: dict, asked: str | None) -> None:
    st.markdown(message["content"])
    meta = []
    if message.get("question") and asked and message["question"].strip() != asked.strip():
        meta.append(f"understood as *“{message['question']}”*")
    if message.get("latency_ms"):
        meta.append(f"{message['latency_ms'] / 1000:.1f} s")
    if meta:
        st.caption(" · ".join(meta))

    queries = message.get("queries") or []
    if queries:
        with st.expander(f"🔎 Searched for ({len(queries)} queries)"):
            for i, q in enumerate(queries):
                st.markdown(f"{i}. {q}" + ("  *(your question)*" if i == 0 else ""))

    citations = message.get("citations") or []
    if not citations:
        return
    st.markdown("**Sources**")
    for c in citations:
        with st.container(border=True):
            left, right = st.columns([3, 2], vertical_alignment="center")
            with left:
                st.markdown(f"**[{c['rank']}]** {c['filename']} · page {c['page_number']}")
            with right:
                st.progress(min(max(c["score"], 0.0), 1.0), text=f"confidence {c['score']:.2f}")
            text = c["text"]
            st.caption(text if len(text) <= 350 else text[:350] + "…")
            found = ", ".join(f"q{i}" for i in c["found_by"])
            link, note = st.columns([1, 2], vertical_alignment="center")
            with link:
                if c.get("url"):
                    st.link_button(f"Open PDF at page {c['page_number']}", c["url"], icon="📄")
                else:
                    st.caption(":gray[document deleted]")
            note.caption(f"found by {found}")


# ---------- conversation ----------
st.title(f"💬 {kb['name']}")
messages = call(api.get_conversation, conversation_id)["messages"] if conversation_id else []
if not messages:
    st.caption(f"Ask anything about the {kb['documents']['indexed']} document(s) in this knowledge base. "
               "Follow-up questions understand the conversation.")

last_question = None
for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            last_question = message["content"]
        else:
            render_answer(message, last_question)

question = st.chat_input("Ask a question about this knowledge base…")
if question:
    if not conversation_id:
        conversation_id = call(api.start_conversation, kb_id)["conversation_id"]
        st.session_state["conversation_id"] = conversation_id
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents and writing the answer… (about 30–60 s)"):
            try:
                api.ask(conversation_id, question)
            except api.ApiError as exc:
                st.error(str(exc))
                st.stop()
    st.rerun()

if conversation_id and messages:
    with st.sidebar, st.popover("Delete this conversation", icon="🗑️", use_container_width=True):
        if st.button("Yes, delete", type="primary"):
            call(api.delete_conversation, conversation_id)
            st.session_state["conversation_id"] = None
            st.rerun()

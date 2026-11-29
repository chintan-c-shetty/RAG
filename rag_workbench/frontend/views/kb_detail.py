"""Screen 4: one knowledge base - upload PDFs, sync, see documents and chunks."""

import streamlit as st

from rag_ui import api
from rag_ui.common import DOC_BADGE, STATUS_BADGE, call, current_kb_id, go, setup_summary

kb_id = current_kb_id()
if not kb_id:
    st.info("Choose a knowledge base first.")
    if st.button("My knowledge bases"):
        go("kbs")
    st.stop()

kb = call(api.get_kb, kb_id)

# ---------- header ----------
head, chat_button = st.columns([4, 1], vertical_alignment="bottom")
with head:
    st.title(kb["name"])
    st.markdown(f"{STATUS_BADGE.get(kb['status'], kb['status'])} &nbsp; {setup_summary(kb)}"
                + ("" if kb["editable"] else " &nbsp; :gray[🔒 settings locked after first sync]"))
    if kb["description"]:
        st.caption(kb["description"])
with chat_button:
    if st.button("Chat", icon="💬", type="primary", use_container_width=True, disabled=kb["documents"]["indexed"] == 0,
                 help=None if kb["documents"]["indexed"] else "Sync at least one document first"):
        go("chat", kb_id=kb_id, conversation_id=None)

with st.expander("Settings"):
    for part in ("embedder", "splitter", "loader", "vector_db"):
        chosen = kb[part]
        st.markdown(f"**{part.replace('_', ' ').capitalize()}:** {chosen['display_name']} `{chosen['config'] or '{}'}`")
    st.caption(f"Collection: `{kb['collection_name']}`")

# ---------- upload ----------
st.subheader("Upload PDFs")
uploader_key = f"uploader-{kb_id}-{st.session_state.get('upload_round', 0)}"
files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True, key=uploader_key,
                         label_visibility="collapsed")
if files and st.button(f"Upload {len(files)} file(s)", icon="⬆️"):
    results = []
    with st.spinner("Uploading…"):
        for f in files:
            try:
                api.upload(kb_id, f.name, f.getvalue())
                results.append(("ok", f"**{f.name}** uploaded — it will be processed by the next sync."))
            except api.ApiError as exc:
                if exc.status == 409 and isinstance(exc.detail, dict):
                    existing = exc.detail.get("existing_document", {})
                    results.append(("dup", f"**{f.name}** is already in this knowledge base as "
                                           f"**{existing.get('filename')}** (uploaded {existing.get('uploaded_at', '')[:10]}). "
                                           "Delete that document below if you want to upload it again."))
                else:
                    results.append(("err", f"**{f.name}**: {exc}"))
    st.session_state["upload_results"] = results
    st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1  # clears the uploader
    st.rerun()

for kind, text in st.session_state.pop("upload_results", []):
    {"ok": st.success, "dup": st.warning, "err": st.error}[kind](text)

# ---------- sync ----------
st.subheader("Sync")
processing = kb["status"] == "processing"


@st.fragment(run_every="2s" if processing else None)
def sync_panel():
    status = call(api.sync_status, kb_id)
    docs = status["documents"]
    if status["status"] == "processing":
        done = docs["indexed"] + docs["failed"]
        current = status["current_document"]
        st.progress(done / docs["total"] if docs["total"] else 0.0,
                    text=f"Processing… {docs['indexed']} indexed, {docs['failed']} failed of {docs['total']}"
                         + (f" · now: **{current['filename']}**" if current else ""))
    elif processing:  # it just finished: refresh the whole page
        st.rerun()
    else:
        waiting = docs["uploaded"] + docs["failed"]
        if status["status"] == "failed" and status["sync_error"]:
            st.error(f"The last sync stopped: {status['sync_error']}")
        if waiting:
            st.write(f"**{waiting}** document(s) waiting to be processed.")
            if st.button("Start sync", icon="▶️", type="primary"):
                try:
                    api.start_sync(kb_id)
                except api.ApiError as exc:
                    st.error(str(exc))
                    st.stop()
                st.rerun(scope="app")
        elif docs["total"]:
            st.success("All documents are processed.")
        else:
            st.caption("Upload a PDF, then start a sync to make it searchable.")
        if status["last_synced_at"]:
            st.caption(f"Last sync finished {status['last_synced_at'][:19].replace('T', ' ')} UTC")


sync_panel()

# ---------- documents ----------
st.subheader("Documents")
documents = call(api.list_documents, kb_id)
if not documents:
    st.caption("No documents yet.")

for doc in documents:
    doc_id = doc["document_id"]
    with st.container(border=True):
        info, actions = st.columns([5, 2], vertical_alignment="center")
        with info:
            size_kb = doc["file_size"] / 1024
            chunks = f" · {doc['chunk_count']} chunks" if doc["status"] == "indexed" else ""
            st.markdown(f"**{doc['filename']}** &nbsp; {DOC_BADGE.get(doc['status'], doc['status'])}")
            st.caption(f"{size_kb:,.0f} KB{chunks} · uploaded {doc['created_at'][:10]}")
            if doc["status"] == "failed":
                error = call(api.get_document, doc_id).get("error")
                st.caption(f":red[{error}] — fix the file, or start a sync to retry.")
        with actions:
            a, b = st.columns(2)
            with a:
                try:
                    st.link_button("Open", api.document_link(doc_id), icon="📄", use_container_width=True)
                except api.ApiError:
                    pass
            with b, st.popover("Delete", icon="🗑️", use_container_width=True,
                               disabled=doc["status"] == "processing"):
                st.write(f"Delete **{doc['filename']}** with its chunks?")
                if st.button("Yes, delete", key=f"del-{doc_id}", type="primary"):
                    try:
                        api.delete_document(doc_id)
                    except api.ApiError as exc:
                        st.error(str(exc))
                        st.stop()
                    st.rerun()
        if doc["status"] == "indexed" and st.toggle("View chunks", key=f"chunks-{doc_id}"):
            for chunk in call(api.document_chunks, doc_id):
                st.markdown(f"**#{chunk['chunk_index']}** · page {chunk['page_number']} · {chunk['char_count']} chars"
                            + (f" · {chunk['token_count']} tokens" if chunk["token_count"] else ""))
                st.text(chunk["text"])

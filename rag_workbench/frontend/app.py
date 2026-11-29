"""RAG Workbench UI (Streamlit). Run from this folder: streamlit run app.py
(or ../run.sh, which starts the backend too). API address: RAG_API_URL.

Login -> My KBs -> Create KB -> KB page (upload + sync) -> Chat with citations.
The UI only calls the HTTP API (rag_ui/api.py); it never touches the database.
"""

import streamlit as st

st.set_page_config(page_title="RAG Workbench", page_icon="📚", layout="wide")

# Paths are relative to this file (Streamlit resolves them from the main script).
login = st.Page("views/login.py", title="Log in", icon="🔑")
kbs = st.Page("views/kbs.py", title="My knowledge bases", icon="📚", default=True)
create_kb = st.Page("views/create_kb.py", title="New knowledge base", icon="➕")
kb_detail = st.Page("views/kb_detail.py", title="Knowledge base", icon="📄")
chat = st.Page("views/chat.py", title="Chat", icon="💬")

# Pages are shared through session_state so views can switch to each other.
st.session_state["pages"] = {"kbs": kbs, "create_kb": create_kb, "kb_detail": kb_detail, "chat": chat, "login": login}

if not st.session_state.get("token"):
    page = st.navigation([login], position="hidden")
else:
    page = st.navigation({"Workbench": [kbs, create_kb, kb_detail, chat]})
    with st.sidebar:
        user = st.session_state.get("user", {})
        st.caption(f"Signed in as **{user.get('username', '')}**")
        if st.button("Log out", icon="🚪", use_container_width=True):
            for key in list(st.session_state):
                del st.session_state[key]
            st.rerun()

page.run()

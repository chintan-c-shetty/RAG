"""The only place the UI talks to the backend: the same HTTP API as Postman.

Every function returns the JSON body or raises ApiError with a message that
can be shown to the user. A 401 logs the user out (token expired).
"""

import os
from typing import Any

import httpx
import streamlit as st

# Where the backend API runs (set by run.sh / docker-compose).
API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000").rstrip("/")

# Answers take 20-60 s (multi-query + LLM); everything else is quick.
TIMEOUT = httpx.Timeout(30.0)
ANSWER_TIMEOUT = httpx.Timeout(900.0, connect=10.0)


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None, detail: Any = None):
        super().__init__(message)
        self.status = status
        self.detail = detail


def _message(detail: Any) -> str:
    """Turn FastAPI error details (string, dict or list of {loc, msg}) into one readable text."""
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict):
        return detail.get("message") or str(detail)
    if isinstance(detail, list):
        parts = []
        for err in detail:
            loc = " > ".join(str(x) for x in err.get("loc", []) if x not in ("body",))
            parts.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
        return "\n".join(parts)
    return str(detail)


def _request(method: str, path: str, *, timeout=TIMEOUT, auth: bool = True, **kwargs) -> Any:
    headers = {}
    token = st.session_state.get("token")
    if auth and token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=timeout, **kwargs)
    except httpx.TimeoutException:
        raise ApiError("The server took too long to answer. Please try again.") from None
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc}).") from None

    if response.status_code == 401 and auth:
        st.session_state.pop("token", None)
        st.session_state.pop("user", None)
        raise ApiError("Your session expired. Please log in again.", 401)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise ApiError(_message(detail), response.status_code, detail)
    if response.status_code == 204 or not response.content:
        return None
    return response.json()


# ---------- auth ----------


def login(username: str, password: str) -> str:
    data = _request("POST", "/auth/login", auth=False, data={"username": username, "password": password})
    return data["access_token"]


def signup(username: str, email: str, password: str, date_of_birth: str) -> dict:
    body = {"username": username, "email": email, "password": password, "date_of_birth": date_of_birth}
    return _request("POST", "/auth/signup", auth=False, json=body)


def me() -> dict:
    return _request("GET", "/users/me")


def health() -> dict:
    return _request("GET", "/health", auth=False)


# ---------- catalog ----------


def catalog(kind: str) -> list[dict]:
    """kind: embedders | splitters | loaders | vector-databases"""
    return _request("GET", f"/catalog/{kind}", auth=False)


def catalog_item(kind: str, key: str, **params) -> dict:
    return _request("GET", f"/catalog/{kind}/{key}", auth=False, params=params)


# ---------- knowledge bases ----------


def list_kbs() -> list[dict]:
    return _request("GET", "/kbs")


def get_kb(kb_id: str) -> dict:
    return _request("GET", f"/kbs/{kb_id}")


def create_kb(body: dict) -> dict:
    return _request("POST", "/kbs", json=body)


def delete_kb(kb_id: str) -> None:
    _request("DELETE", f"/kbs/{kb_id}")


def upload(kb_id: str, filename: str, content: bytes) -> dict:
    files = {"file": (filename, content, "application/pdf")}
    return _request("POST", f"/kbs/{kb_id}/documents", files=files, timeout=httpx.Timeout(300.0))


def start_sync(kb_id: str) -> dict:
    return _request("POST", f"/kbs/{kb_id}/sync")


def sync_status(kb_id: str) -> dict:
    return _request("GET", f"/kbs/{kb_id}/sync")


# ---------- documents ----------


def list_documents(kb_id: str) -> list[dict]:
    return _request("GET", "/documents", params={"kb_id": kb_id, "limit": 200})["items"]


def get_document(document_id: str) -> dict:
    return _request("GET", f"/documents/{document_id}")


def document_chunks(document_id: str) -> list[dict]:
    return _request("GET", f"/documents/{document_id}/chunks", params={"limit": 200})["items"]


def document_link(document_id: str) -> str:
    return _request("GET", f"/documents/{document_id}/link")["url"]


def delete_document(document_id: str) -> None:
    _request("DELETE", f"/documents/{document_id}")


# ---------- conversations ----------


def list_conversations(kb_id: str) -> list[dict]:
    return _request("GET", "/conversations", params={"kb_id": kb_id, "limit": 100})


def start_conversation(kb_id: str) -> dict:
    return _request("POST", "/conversations", json={"kb_id": kb_id})


def get_conversation(conversation_id: str) -> dict:
    return _request("GET", f"/conversations/{conversation_id}")


def delete_conversation(conversation_id: str) -> None:
    _request("DELETE", f"/conversations/{conversation_id}")


def ask(conversation_id: str, question: str) -> dict:
    return _request("POST", f"/conversations/{conversation_id}/messages",
                    json={"question": question}, timeout=ANSWER_TIMEOUT)

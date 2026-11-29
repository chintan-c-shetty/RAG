"""User API tests against the real Postgres. Needs `docker compose up postgres` + migrations."""

import uuid
from datetime import UTC, date, datetime, timedelta

import jwt
import psycopg
import pytest
from fastapi.testclient import TestClient

from rag_workbench.api.main import app
from rag_workbench.config import settings

from .conftest import POSTGRES_UP

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not POSTGRES_UP, reason="postgres not running"),
]

PREFIX = "pytest_"
PASSWORD = "s3cret-pass"


@pytest.fixture(scope="module")
def client():
    # One client (one event loop) for the module, so pooled async connections stay valid.
    with TestClient(app) as c:
        yield c
    url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:
        conn.execute("DELETE FROM users WHERE username LIKE %s", (PREFIX + "%",))


def new_user_payload(**overrides) -> dict:
    tag = uuid.uuid4().hex[:8]
    payload = {
        "username": f"{PREFIX}{tag}",
        "email": f"{PREFIX}{tag}@Example.com",
        "password": PASSWORD,
        "date_of_birth": "1995-05-17",
    }
    return payload | overrides


def signup(client, **overrides) -> dict:
    payload = new_user_payload(**overrides)
    response = client.post("/auth/signup", json=payload)
    assert response.status_code == 201, response.text
    return payload | {"user_id": response.json()["user_id"]}


def login(client, login: str, password: str = PASSWORD):
    return client.post("/auth/login", data={"username": login, "password": password})


def auth_header(client, user: dict) -> dict:
    token = login(client, user["username"]).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------- signup ----------


def test_signup_returns_profile_without_password(client):
    payload = new_user_payload()
    response = client.post("/auth/signup", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert body["username"] == payload["username"]
    assert body["email"] == payload["email"].lower()  # emails are stored lower-case
    assert body["date_of_birth"] == "1995-05-17"
    assert body["is_active"] is True
    assert "password" not in body and "password_hash" not in body


def test_signup_duplicate_username_and_email_conflict(client):
    user = signup(client)
    dup_username = client.post("/auth/signup", json=new_user_payload(username=user["username"]))
    assert dup_username.status_code == 409
    assert dup_username.json()["detail"] == "username already registered"

    dup_email = client.post("/auth/signup", json=new_user_payload(email=user["email"].upper()))
    assert dup_email.status_code == 409
    assert dup_email.json()["detail"] == "email already registered"


@pytest.mark.parametrize("field, value", [
    ("email", "not-an-email"),
    ("password", "short"),
    ("username", "a b"),
    ("username", "ab"),
    ("date_of_birth", (date.today() + timedelta(days=1)).isoformat()),
])
def test_signup_validation_errors(client, field, value):
    response = client.post("/auth/signup", json=new_user_payload(**{field: value}))
    assert response.status_code == 422


# ---------- login ----------


def test_login_with_username_or_email(client):
    user = signup(client)
    for login_value in (user["username"], user["email"], user["email"].upper()):
        response = login(client, login_value)
        assert response.status_code == 200, login_value
        body = response.json()
        assert body["token_type"] == "bearer"
        assert body["expires_in"] == settings.access_token_minutes * 60


def test_login_wrong_password_or_unknown_user(client):
    user = signup(client)
    assert login(client, user["username"], "wrong-password").status_code == 401
    assert login(client, f"{PREFIX}nobody").status_code == 401


# ---------- /users/me ----------


def test_me_requires_valid_token(client):
    assert client.get("/users/me").status_code == 401
    assert client.get("/users/me", headers={"Authorization": "Bearer garbage"}).status_code == 401

    user = signup(client)
    expired = jwt.encode(
        {"sub": user["user_id"], "exp": datetime.now(UTC) - timedelta(minutes=1)},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    assert client.get("/users/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_me_returns_logged_in_user(client):
    user = signup(client)
    response = client.get("/users/me", headers=auth_header(client, user))
    assert response.status_code == 200
    assert response.json()["user_id"] == user["user_id"]


def test_update_profile_fields(client):
    user = signup(client)
    headers = auth_header(client, user)
    new_name = f"{PREFIX}{uuid.uuid4().hex[:8]}"
    response = client.patch("/users/me", headers=headers,
                            json={"username": new_name, "date_of_birth": "1990-01-02"})
    assert response.status_code == 200
    assert response.json()["username"] == new_name
    assert response.json()["date_of_birth"] == "1990-01-02"
    assert response.json()["email"] == user["email"].lower()  # untouched


def test_update_to_taken_username_conflicts_but_own_is_fine(client):
    alice, bob = signup(client), signup(client)
    headers = auth_header(client, alice)
    assert client.patch("/users/me", headers=headers, json={"username": bob["username"]}).status_code == 409
    assert client.patch("/users/me", headers=headers, json={"username": alice["username"]}).status_code == 200


def test_change_password_needs_correct_current_password(client):
    user = signup(client)
    headers = auth_header(client, user)

    missing = client.patch("/users/me", headers=headers, json={"new_password": "brand-new-pass"})
    assert missing.status_code == 422

    wrong = client.patch("/users/me", headers=headers,
                         json={"new_password": "brand-new-pass", "current_password": "nope"})
    assert wrong.status_code == 400

    ok = client.patch("/users/me", headers=headers,
                      json={"new_password": "brand-new-pass", "current_password": PASSWORD})
    assert ok.status_code == 200
    assert login(client, user["username"], PASSWORD).status_code == 401
    assert login(client, user["username"], "brand-new-pass").status_code == 200


def test_update_rejects_unknown_fields(client):
    user = signup(client)
    response = client.patch("/users/me", headers=auth_header(client, user), json={"is_active": False})
    assert response.status_code == 422

import uuid

import httpx
import pytest

from rag_workbench import storage

from .conftest import MINIO_UP

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not MINIO_UP, reason="minio not running"),
]


@pytest.fixture
def kb_id():
    """A fresh KB id; everything stored under it is removed after the test."""
    kb = uuid.uuid4()
    yield kb
    storage.delete_prefix(storage.kb_prefix(kb))


def test_document_key_layout_and_strips_folders():
    kb, doc = uuid.uuid4(), uuid.uuid4()
    assert storage.document_key(kb, doc, "../../etc/a.pdf") == f"kb/{kb}/{doc}/a.pdf"


def test_upload_exists_read_delete(kb_id):
    key = storage.document_key(kb_id, uuid.uuid4(), "a.pdf")
    storage.upload_bytes(b"%PDF-1.4 hello", key, "application/pdf")

    assert storage.file_exists(key)
    assert storage.read_bytes(key) == b"%PDF-1.4 hello"

    storage.delete_file(key)
    assert not storage.file_exists(key)
    storage.delete_file(key)  # deleting again is fine


def test_upload_from_disk(kb_id, tmp_path):
    local = tmp_path / "b.pdf"
    local.write_bytes(b"from disk")
    key = storage.upload_file(local, storage.document_key(kb_id, uuid.uuid4(), "b.pdf"))
    assert storage.read_bytes(key) == b"from disk"


def test_download_to_temp_cleans_up(kb_id):
    key = storage.document_key(kb_id, uuid.uuid4(), "c.pdf")
    storage.upload_bytes(b"content", key)

    with storage.download_to_temp(key) as path:
        assert path.suffix == ".pdf"
        assert path.read_bytes() == b"content"
    assert not path.exists()


def test_download_to_temp_cleans_up_on_error(kb_id):
    key = storage.document_key(kb_id, uuid.uuid4(), "d.pdf")
    storage.upload_bytes(b"content", key)

    with pytest.raises(RuntimeError):
        with storage.download_to_temp(key) as path:
            raise RuntimeError("processing failed")
    assert not path.exists()


def test_download_missing_file_raises():
    with pytest.raises(storage.StorageError):
        with storage.download_to_temp("kb/nope/nope/missing.pdf"):
            pass


def test_presigned_url_downloads_file(kb_id):
    key = storage.document_key(kb_id, uuid.uuid4(), "e.pdf")
    storage.upload_bytes(b"cite me", key, "application/pdf")

    url = storage.presigned_url(key, minutes=5)
    assert "X-Amz-Signature" in url
    assert httpx.get(url).content == b"cite me"


def test_presigned_url_is_rejected_when_tampered(kb_id):
    key = storage.document_key(kb_id, uuid.uuid4(), "f.pdf")
    storage.upload_bytes(b"secret", key)

    url = storage.presigned_url(key).replace("f.pdf", "g.pdf")
    assert httpx.get(url).status_code == 403


def test_delete_prefix_removes_whole_kb(kb_id):
    for name in ("1.pdf", "2.pdf", "3.pdf"):
        storage.upload_bytes(b"x", storage.document_key(kb_id, uuid.uuid4(), name))

    assert storage.delete_prefix(storage.kb_prefix(kb_id)) == 3
    assert storage.list_keys(storage.kb_prefix(kb_id)) == []


def test_delete_prefix_refuses_empty_prefix():
    with pytest.raises(ValueError):
        storage.delete_prefix("/")

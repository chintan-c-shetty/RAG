"""File storage in MinIO (S3-compatible). Every uploaded document lives here.

Object keys look like:  kb/<kb_id>/<document_id>/<filename>

Typical use:

    key = document_key(kb_id, document_id, "report.pdf")
    upload_stream(file, key, size, content_type="application/pdf")

    with download_to_temp(key) as path:   # temp file, deleted afterwards
        pages = loader(path).load()

    url = presigned_url(key)               # temporary link for citations

The MinIO client is synchronous. From async code (FastAPI routes) call these
through `await asyncio.to_thread(func, ...)` so the event loop is not blocked.
"""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import urllib3
from minio import Minio
from minio.deleteobjects import DeleteObject
from minio.error import S3Error

from .config import settings

_NOT_FOUND = {"NoSuchKey", "NoSuchObject"}


class StorageError(Exception):
    """A storage call failed (MinIO down, wrong keys, missing file, ...)."""


# ---------- clients ----------


@lru_cache
def _client() -> Minio:
    """Client for real reads and writes (inside docker: http://minio:9000)."""
    # Fail fast when MinIO is down (the default retries for a long time).
    http = urllib3.PoolManager(
        timeout=urllib3.Timeout(connect=3, read=60),
        retries=urllib3.Retry(total=2, backoff_factor=0.2, status_forcelist=[500, 502, 503, 504]),
    )
    return Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
        region=settings.minio_region,
        http_client=http,
    )


@lru_cache
def _public_client() -> Minio:
    """Client used only to sign presigned URLs.

    A presigned URL is signed for one host name, so it must be signed with the
    address the *browser* uses (localhost:9000), not the docker-internal one.
    Signing is done locally; this client never makes a network call because
    the region is given.
    """
    return Minio(
        settings.minio_public_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_public_secure,
        region=settings.minio_region,
    )


# ---------- keys ----------


def document_key(kb_id, document_id, filename: str) -> str:
    """Object key for a KB document: kb/<kb_id>/<document_id>/<filename>."""
    safe_name = Path(filename).name  # drop any folder parts sent by the client
    return f"kb/{kb_id}/{document_id}/{safe_name}"


def kb_prefix(kb_id) -> str:
    """Prefix holding every file of one KB (use with delete_prefix)."""
    return f"kb/{kb_id}/"


# ---------- bucket ----------


def ensure_bucket(bucket: str | None = None) -> None:
    """Create the bucket if it does not exist yet (called on API startup)."""
    bucket = bucket or settings.minio_bucket
    try:
        if not _client().bucket_exists(bucket):
            _client().make_bucket(bucket)
    except S3Error as exc:
        # Another process may have created it at the same moment.
        if exc.code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            raise StorageError(f"could not create bucket '{bucket}': {exc}") from exc


# ---------- upload ----------


def upload_file(local_path: str | Path, key: str, content_type: str = "application/octet-stream") -> str:
    """Upload a file from disk. Returns the key."""
    try:
        _client().fput_object(settings.minio_bucket, key, str(local_path), content_type=content_type)
    except S3Error as exc:
        raise StorageError(f"upload failed for '{key}': {exc}") from exc
    return key


def upload_stream(
    data: BinaryIO,
    key: str,
    size: int = -1,
    content_type: str = "application/octet-stream",
) -> str:
    """Upload from an open file object (e.g. FastAPI's UploadFile.file). Returns the key.

    Args:
        size: Bytes to read; -1 if unknown (MinIO then uploads in 10 MB parts).
    """
    try:
        _client().put_object(
            settings.minio_bucket,
            key,
            data,
            length=size,
            content_type=content_type,
            part_size=10 * 1024 * 1024 if size < 0 else 0,
        )
    except S3Error as exc:
        raise StorageError(f"upload failed for '{key}': {exc}") from exc
    return key


def upload_bytes(content: bytes, key: str, content_type: str = "application/octet-stream") -> str:
    """Upload bytes already in memory. Returns the key."""
    import io

    return upload_stream(io.BytesIO(content), key, len(content), content_type)


# ---------- download ----------


@contextmanager
def download_to_temp(key: str) -> Iterator[Path]:
    """Download an object to a temp file; the file is deleted when the block ends.

        with download_to_temp(key) as path:
            process(path)
        # path is gone here, even if process() raised

    The temp file keeps the original extension, because some loaders use it.
    """
    suffix = Path(key).suffix
    fd, tmp = tempfile.mkstemp(prefix="rag_", suffix=suffix)
    os.close(fd)
    path = Path(tmp)
    try:
        try:
            _client().fget_object(settings.minio_bucket, key, str(path))
        except S3Error as exc:
            raise StorageError(f"download failed for '{key}': {exc}") from exc
        yield path
    finally:
        path.unlink(missing_ok=True)


def read_bytes(key: str) -> bytes:
    """Read a whole object into memory (fine for small files only)."""
    response = None
    try:
        response = _client().get_object(settings.minio_bucket, key)
        return response.read()
    except S3Error as exc:
        raise StorageError(f"read failed for '{key}': {exc}") from exc
    finally:
        if response is not None:
            response.close()
            response.release_conn()


# ---------- links ----------


def presigned_url(key: str, minutes: int | None = None, download_name: str | None = None) -> str:
    """Temporary link to read one file, e.g. for citations.

    Args:
        minutes: How long the link works (default: settings.presigned_url_minutes,
            max 7 days).
        download_name: If given, the browser saves the file under this name;
            otherwise PDFs open inline in the browser.
    """
    minutes = minutes or settings.presigned_url_minutes
    headers = None
    if download_name:
        headers = {"response-content-disposition": f'attachment; filename="{Path(download_name).name}"'}
    return _public_client().presigned_get_object(
        settings.minio_bucket,
        key,
        expires=timedelta(minutes=minutes),
        response_headers=headers,
    )


# ---------- info ----------


def file_exists(key: str) -> bool:
    """True if the object exists."""
    try:
        _client().stat_object(settings.minio_bucket, key)
        return True
    except S3Error as exc:
        if exc.code in _NOT_FOUND:
            return False
        raise StorageError(f"stat failed for '{key}': {exc}") from exc


def list_keys(prefix: str = "") -> list[str]:
    """All object keys under a prefix (e.g. kb_prefix(kb_id))."""
    try:
        return [obj.object_name for obj in _client().list_objects(settings.minio_bucket, prefix=prefix, recursive=True)]
    except S3Error as exc:
        raise StorageError(f"list failed for '{prefix}': {exc}") from exc


# ---------- delete ----------


def delete_file(key: str) -> None:
    """Delete one object. Deleting a missing key is not an error."""
    try:
        _client().remove_object(settings.minio_bucket, key)
    except S3Error as exc:
        raise StorageError(f"delete failed for '{key}': {exc}") from exc


def delete_prefix(prefix: str) -> int:
    """Delete every object under a prefix (e.g. a whole KB). Returns how many.

    Raises:
        ValueError: If prefix is empty (that would wipe the bucket).
    """
    if not prefix.strip("/"):
        raise ValueError("refusing to delete with an empty prefix")
    keys = list_keys(prefix)
    if not keys:
        return 0
    # remove_objects is lazy: errors only appear while iterating.
    errors = list(_client().remove_objects(settings.minio_bucket, (DeleteObject(k) for k in keys)))
    if errors:
        raise StorageError(f"could not delete {len(errors)} of {len(keys)} objects under '{prefix}'")
    return len(keys)


# ---------- health ----------


def check() -> None:
    """Raise if MinIO is unreachable or the bucket is missing (used by /health)."""
    if not _client().bucket_exists(settings.minio_bucket):
        raise StorageError(f"bucket '{settings.minio_bucket}' does not exist")

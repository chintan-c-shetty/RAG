import pytest
from pydantic import ValidationError

from rag_workbench.core import build, get
from rag_workbench.core.component_config import config_schema


def schema(kind, key):
    return config_schema(get(kind, key).Config)


def test_embedder_schemas_only_hold_user_settings():
    hf = schema("embedder", "bge-small")
    assert list(hf) == ["batch_size", "normalize"]  # device is a server setting now
    assert hf["batch_size"] == {
        "type": "integer", "minimum": 1, "maximum": 512, "default": 32,
        "required": False, "nullable": False, "description": "Chunks embedded per batch.",
    }
    assert list(schema("embedder", "qwen3-embedding")) == ["keep_alive"]  # no server URL


def test_embedders_declare_limits():
    for key, max_tokens, dim in [("bge-small", 512, 384), ("mpnet", 384, 768), ("qwen3-embedding", 8192, 1024)]:
        cls = get("embedder", key)
        assert (cls.max_tokens, cls.dim) == (max_tokens, dim)
        assert cls.tokenizer
    assert [k for k in ("bge-small", "mpnet", "qwen3-embedding") if get("embedder", k).is_default] == ["bge-small"]


def test_no_secrets_or_server_addresses_in_user_settings():
    assert schema("vectorstore", "qdrant") == {}
    assert "password" not in schema("loader", "pymupdf")
    assert "password" not in schema("loader", "pypdf")
    for kind, key in [("embedder", "bge-small"), ("embedder", "qwen3-embedding"), ("vectorstore", "qdrant"),
                      ("loader", "pymupdf"), ("loader", "pypdf"), ("splitter", "recursive"), ("splitter", "token")]:
        assert not any(field.get("secret") for field in schema(kind, key).values()), (kind, key)


def test_loader_schemas():
    assert schema("loader", "pymupdf")["extract_tables"]["enum"] == ["markdown", "html", "csv"]
    assert schema("loader", "pypdf")["extraction_mode"]["default"] == "plain"


def test_splitter_schemas():
    recursive = schema("splitter", "recursive")
    assert (recursive["chunk_size"]["default"], recursive["chunk_overlap"]["default"]) == (800, 80)
    assert set(schema("splitter", "token")) == {"chunk_size", "chunk_overlap"}  # tokenizer comes from the embedder


def test_token_splitter_needs_the_embedder_tokenizer():
    with pytest.raises(ValueError, match="tokenizer_name"):
        build("splitter", "token")


# ---------- validation (same model used when a KB is created) ----------


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValidationError, match="chunk_overlap must be smaller"):
        get("splitter", "recursive").Config(chunk_size=100, chunk_overlap=100)


def test_unknown_setting_rejected():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        get("vectorstore", "qdrant").Config(urll="http://x")


def test_out_of_range_rejected():
    with pytest.raises(ValidationError):
        get("embedder", "bge-small").Config(batch_size=0)
    with pytest.raises(ValidationError, match="Extra inputs"):
        get("embedder", "bge-small").Config(device="cuda")  # not a user setting


def test_settings_reach_the_component():
    splitter = build("splitter", {"name": "recursive", "params": {"chunk_size": 120, "chunk_overlap": 10}})
    assert (splitter.chunk_size, splitter.chunk_overlap) == (120, 10)
    with pytest.raises(ValidationError):
        build("splitter", {"name": "recursive", "params": {"chunk_size": 120, "chunk_overlap": 500}})

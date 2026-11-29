import pytest

from rag_workbench.core import RegistryError, available, build, build_pipeline, describe, register

# ---------- built-ins ----------


def test_builtin_components_are_registered():
    assert available("embedder") == ["bge-small", "mpnet", "qwen3-embedding"]
    assert available("vectorstore") == ["qdrant"]
    assert available("loader") == ["pymupdf", "pypdf"]
    assert available("splitter") == ["recursive", "semantic", "token"]
    assert available("llm") == ["ollama"]
    assert available("query_transform") == ["multi_query", "none"]
    assert available("reranker") == ["rrf"]


def test_describe_embedders_without_loading_models():
    by_name = {e["name"]: e for e in describe("embedder")}
    assert by_name["bge-small"]["dim"] == 384
    assert by_name["mpnet"]["dim"] == 768
    assert by_name["qwen3-embedding"]["dim"] == 1024
    assert by_name["qwen3-embedding"]["provider"] == "ollama"
    assert all(e["description"] for e in by_name.values())


def test_build_builtin_splitter_from_config():
    splitter = build("splitter", {"name": "recursive", "params": {"chunk_size": 50, "chunk_overlap": 5}})
    assert splitter.chunk_size == 50
    assert splitter.split_text("word " * 40)


# ---------- dummy component ----------


def test_register_dummy_and_build_from_config(clean_registry):
    @register("loader", "Dummy")
    class Dummy:
        """A loader that remembers its file."""

        def __init__(self, file_path, mode="fast"):
            self.file_path = file_path
            self.mode = mode

    assert Dummy.name == "dummy"  # names are normalised to lower case
    loader = build("loader", {"name": " DUMMY ", "params": {"mode": "slow"}}, file_path="a.pdf")
    assert (loader.file_path, loader.mode) == ("a.pdf", "slow")


def test_build_pipeline_from_config_dict():
    pipeline = build_pipeline({
        "splitter": [{"name": "recursive"}, {"name": "recursive", "params": {"chunk_size": 100}}],
    })
    assert [s.chunk_size for s in pipeline["splitter"]] == [800, 100]


def test_runtime_kwargs_override_params(clean_registry):
    @register("loader", "dummy")
    class Dummy:
        def __init__(self, file_path):
            self.file_path = file_path

    assert build("loader", {"name": "dummy", "params": {"file_path": "a"}}, file_path="b").file_path == "b"


# ---------- errors ----------


def test_unknown_name_lists_options():
    with pytest.raises(RegistryError, match="Available: bge-small, mpnet, qwen3-embedding"):
        build("embedder", "nope")


def test_unknown_kind():
    with pytest.raises(RegistryError, match="Unknown kind"):
        register("not-a-kind", "x")


def test_duplicate_name_rejected(clean_registry):
    @register("llm", "dup")
    class A:
        pass

    with pytest.raises(RegistryError, match="already registered"):

        @register("llm", "dup")
        class B:
            pass


def test_bad_config_shapes():
    with pytest.raises(RegistryError, match="needs a 'name'"):
        build("splitter", {"params": {}})
    with pytest.raises(RegistryError, match="unknown keys"):
        build("splitter", {"name": "recursive", "chunk_size": 10})
    with pytest.raises(RegistryError, match="must be a name or a mapping"):
        build("splitter", 42)

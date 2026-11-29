"""Import every built-in component package so its @register lines run.

Heavy libraries (torch, transformers) are imported lazily inside
constructors, so this is cheap and listing components never loads a model.
"""

import importlib

BUILTIN_PACKAGES = (
    "rag_workbench.loaders",
    "rag_workbench.splitters",
    "rag_workbench.embedders",
    "rag_workbench.vectorstores",
    "rag_workbench.llms",
    "rag_workbench.retrieval",
)


def load_builtins() -> None:
    for package in BUILTIN_PACKAGES:
        importlib.import_module(package)

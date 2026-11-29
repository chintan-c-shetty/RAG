"""Retrieval building blocks, each swappable through the registry.

    query_transform: question -> search queries      ("none", "multi_query"; later "hyde")
    reranker:        ranked lists -> one top-N list  ("rrf"; later a cross-encoder)

services/retrieval.py puts them together.
"""

from .base import BaseQueryTransform, BaseReranker, Hit
from .query_transforms import MultiQueryTransform, NoTransform
from .rerankers import RRFReranker

__all__ = ["BaseQueryTransform", "BaseReranker", "Hit", "MultiQueryTransform", "NoTransform", "RRFReranker"]

"""Embedders that turn sentences into vectors."""

from .base import Embedder
from .sentence_transformer import SentenceTransformerEmbedder

__all__ = ["Embedder", "SentenceTransformerEmbedder"]

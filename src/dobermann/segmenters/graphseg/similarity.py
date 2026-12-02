"""Similarity of all sentence pairs, the input of the GraphSeg graph."""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityMatrix(ABC):
    """Abstract interface for the similarity of all sentence pairs.

    The first stage after embedding in `GraphSegPipeline`. An implementation
    must implement `compute`; higher values must mean more similar, because
    the graph builder connects similar sentences.
    """

    @abstractmethod
    def compute(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute the similarity of every pair of sentences.

        Args:
            embeddings: One embedding per sentence, in order, as returned by
                `Embedder.embed`.

        Returns:
            A matrix of shape ``(len(embeddings), len(embeddings))`` whose
            entry ``[i, j]`` is the similarity of sentences ``i`` and ``j``.
        """
        ...


class CosineSimilarityMatrix(SimilarityMatrix):
    """Cosine similarity of all pairs of sentence embeddings."""

    def compute(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute the cosine similarity of every pair of embeddings.

        Args:
            embeddings: One embedding per sentence, in order.

        Returns:
            A symmetric matrix of shape ``(len(embeddings), len(embeddings))``
            of cosine similarities between -1 and 1.
        """
        return cosine_similarity(embeddings)

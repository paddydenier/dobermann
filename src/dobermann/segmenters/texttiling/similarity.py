"""Similarity of adjacent sentences, the TextTiling signal."""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class Similarity(ABC):
    """Abstract interface for the similarity of adjacent sentences.

    The first stage after embedding in `TextTilingPipeline`: it turns the
    sentence embeddings into a similarity signal. An implementation must
    implement `compute`; higher values must mean more similar, because the
    boundary detector looks for drops in the signal.
    """

    @abstractmethod
    def compute(self, embeddings: np.ndarray) -> list[float]:
        """Compute the similarity of each adjacent sentence pair.

        Args:
            embeddings: One embedding per sentence, in order, as returned by
                `Embedder.embed`.

        Returns:
            One similarity per adjacent sentence pair, ``len(embeddings) - 1``
            values: value ``i`` is the similarity of sentences ``i`` and
            ``i + 1``.
        """
        ...


class CosineSimilarity(Similarity):
    """Cosine similarity of adjacent sentence embeddings."""

    def compute(self, embeddings: np.ndarray) -> list[float]:
        """Compute the cosine similarity of each adjacent embedding pair.

        Args:
            embeddings: One embedding per sentence, in order.

        Returns:
            One cosine similarity, between -1 and 1, per adjacent sentence
            pair: ``len(embeddings) - 1`` values.
        """
        similarities = []

        for i in range(len(embeddings) - 1):
            sim = cosine_similarity(
                [embeddings[i]],
                [embeddings[i + 1]],
            )[0][0]

            similarities.append(sim)

        return similarities

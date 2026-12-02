"""The embedder interface."""

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Abstract interface for turning sentences into vectors.

    The segmenter pipelines embed the sentences first and compare the
    embeddings. An implementation must implement `embed`.
    """

    @abstractmethod
    def embed(self, sentences: list[str]) -> np.ndarray:
        """Embed each sentence as a vector.

        Args:
            sentences: The sentences to embed, in order.

        Returns:
            One embedding per sentence, in the order of ``sentences``, as an
            array of shape ``(len(sentences), embedding_dim)``.
        """
        ...

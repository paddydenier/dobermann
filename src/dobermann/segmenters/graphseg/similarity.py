from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityMatrix(ABC):
    @abstractmethod
    def compute(self, embeddings: np.ndarray) -> np.ndarray: ...


class CosineSimilarityMatrix(SimilarityMatrix):
    def compute(self, embeddings: np.ndarray) -> np.ndarray:
        return cosine_similarity(embeddings)

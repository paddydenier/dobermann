"""Construction of the GraphSeg sentence graph."""

from abc import ABC, abstractmethod

import networkx as nx
import numpy as np


class GraphBuilder(ABC):
    """Abstract interface for building the sentence graph.

    Runs on the similarity matrix in `GraphSegPipeline`. An implementation
    must implement `build`.
    """

    @abstractmethod
    def build(self, sim_matrix: np.ndarray) -> nx.Graph:
        """Build the sentence graph from the similarity matrix.

        Args:
            sim_matrix: The similarity of every pair of sentences, as returned
                by `SimilarityMatrix.compute`.

        Returns:
            A graph with one node per sentence, numbered ``0`` to
            ``len(sim_matrix) - 1`` in sentence order.
        """
        ...


class WeightedGraphBuilder(GraphBuilder):
    """Connect nearby similar sentences with distance-weighted edges.

    Two sentences ``i < j`` are connected if they are at most
    ``max_distance`` sentences apart and their similarity is at least
    ``min_similarity``. The edge weight is the similarity damped by the
    distance: ``similarity * exp(-decay * (j - i))``. Edges with a weight
    of 0 or less are left out.

    Args:
        max_distance: Largest distance, in sentences, between two connected
            sentences.
        min_similarity: Smallest similarity of two connected sentences.
        decay: How fast the edge weight decreases with the distance.
    """

    def __init__(
        self,
        max_distance: int = 15,
        min_similarity: float = 0.30,
        decay: float = 0.15,
    ):
        self.max_distance = max_distance
        self.min_similarity = min_similarity
        self.decay = decay

    def build(self, sim_matrix: np.ndarray) -> nx.Graph:
        """Build the weighted sentence graph.

        Args:
            sim_matrix: The similarity of every pair of sentences. Only the
                entries ``[i, j]`` with ``i < j`` are read.

        Returns:
            An undirected graph with one node per sentence, numbered in
            sentence order, and the edges described above, whose weights are
            stored in the ``weight`` attribute.
        """
        n = len(sim_matrix)
        graph = nx.Graph()

        for i in range(n):
            graph.add_node(i)

        for i in range(n):
            for j in range(
                i + 1,
                min(n, i + self.max_distance + 1),
            ):
                sim = float(sim_matrix[i, j])

                if sim < self.min_similarity:
                    continue

                distance = abs(i - j)
                weight = sim * np.exp(-self.decay * distance)

                if weight > 0:
                    graph.add_edge(i, j, weight=weight)

        return graph

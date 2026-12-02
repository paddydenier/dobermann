"""Community detection in the GraphSeg sentence graph."""

from abc import ABC, abstractmethod

import networkx as nx


class CommunityDetector(ABC):
    """Abstract interface for finding communities in the sentence graph.

    Runs on the sentence graph in `GraphSegPipeline`. An implementation must
    implement `detect`.
    """

    @abstractmethod
    def detect(self, graph: nx.Graph) -> list[list[int]]:
        """Group the nodes of the graph into communities.

        Args:
            graph: The sentence graph, one node per sentence, as returned by
                `GraphBuilder.build`.

        Returns:
            The communities, each a list of node (sentence) indices.
        """
        ...


class GreedyModularityCommunityDetector(CommunityDetector):
    """Find communities by greedy modularity maximization.

    Uses networkx's ``greedy_modularity_communities`` on the edge weights.
    """

    def detect(self, graph: nx.Graph) -> list[list[int]]:
        """Find the communities with the highest modularity found greedily.

        Args:
            graph: The sentence graph, with edge weights in the ``weight``
                attribute.

        Returns:
            The communities in the order networkx returns them, each a sorted
            list of node (sentence) indices.
        """
        communities = nx.algorithms.community.greedy_modularity_communities(
            graph,
            weight="weight",
        )

        return [sorted(list(c)) for c in communities]

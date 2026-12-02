"""Labeling of sentences with their GraphSeg community."""

from abc import ABC, abstractmethod


class Labeler(ABC):
    """Abstract interface for labeling each sentence with its community.

    Runs on the communities in `GraphSegPipeline`. An implementation must
    implement `label`.
    """

    @abstractmethod
    def label(
        self,
        communities: list[list[int]],
        n_sentences: int,
    ) -> list[int]:
        """Give each sentence a label.

        Args:
            communities: The communities, each a list of sentence indices, as
                returned by `CommunityDetector.detect`.
            n_sentences: The number of sentences that are segmented.

        Returns:
            One label per sentence, ``n_sentences`` values in sentence order.
        """
        ...


class CommunityLabeler(Labeler):
    """Label each sentence with the index of its community."""

    def label(
        self,
        communities: list[list[int]],
        n_sentences: int,
    ) -> list[int]:
        """Label each sentence with the index of its community.

        A sentence in community ``communities[c]`` gets label ``c``. Each
        sentence in no community gets a label of its own, counting up from
        ``len(communities)``.

        Args:
            communities: The communities, each a list of sentence indices.
            n_sentences: The number of sentences that are segmented.

        Returns:
            One label per sentence, ``n_sentences`` values in sentence order.
        """
        labels = [-1] * n_sentences

        for cid, community in enumerate(communities):
            for idx in community:
                labels[idx] = cid

        # Isolated nodes remain unique singleton labels.
        next_label = len(communities)

        for i in range(n_sentences):
            if labels[i] == -1:
                labels[i] = next_label
                next_label += 1

        return labels

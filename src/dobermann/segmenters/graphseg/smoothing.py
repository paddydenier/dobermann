"""Smoothing of the GraphSeg sentence labels."""

from abc import ABC, abstractmethod

import numpy as np


class LabelSmoother(ABC):
    """Abstract interface for smoothing the sentence labels.

    Runs on the sentence labels in `GraphSegPipeline`, which calls it with
    ``window=2``. An implementation must implement `smooth`.
    """

    @abstractmethod
    def smooth(
        self,
        labels: list[int],
        window: int = 2,
    ) -> list[int]:
        """Smooth the labels.

        Args:
            labels: One label per sentence, in sentence order, as returned by
                `Labeler.label`.
            window: Size of the neighborhood, in sentences on each side.

        Returns:
            The smoothed labels, one per sentence.
        """
        ...


class MajorityVoteSmoother(LabelSmoother):
    """Replace each label by the most frequent label around it."""

    def smooth(
        self,
        labels: list[int],
        window: int = 2,
    ) -> list[int]:
        """Majority-vote smoothing.

        Each label is replaced by the most frequent of the original labels
        from ``window`` sentences before to ``window`` sentences after it
        (fewer at the edges). On a tie, the smallest label wins. For
        example, with ``window=2`` the labels ``A A B A A`` become
        ``A A A A A``.

        Args:
            labels: One label per sentence, in sentence order.
            window: Number of sentences on each side in the neighborhood.

        Returns:
            The smoothed labels, one per sentence.
        """
        smoothed = labels.copy()
        n = len(labels)

        for i in range(n):
            left = max(0, i - window)
            right = min(n, i + window + 1)

            neighborhood = labels[left:right]

            values, counts = np.unique(neighborhood, return_counts=True)
            majority = values[np.argmax(counts)]

            smoothed[i] = int(majority)

        return smoothed

"""Conversion of GraphSeg sentence labels into segment lengths."""

from abc import ABC, abstractmethod


class LabelPostProcessor(ABC):
    """Abstract interface for postprocessing segmentation results.

    The last stage of `GraphSegPipeline`: it turns the smoothed sentence
    labels into segment lengths. An implementation must implement `process`.
    """

    @abstractmethod
    def process(self, labels: list[int]) -> list[int]:
        """Turn the sentence labels into segment lengths.

        Args:
            labels: One label per sentence, in sentence order.

        Returns:
            The number of sentences in each segment, in order.
        """
        ...


class LabelsToLengthsPostProcessor(LabelPostProcessor):
    """Convert contiguous labels into segment lengths."""

    def process(self, labels: list[int]) -> list[int]:
        """Turn each run of equal consecutive labels into one segment.

        A label that comes back after a different one starts a new segment.

        Args:
            labels: One label per sentence, in sentence order.

        Returns:
            The length of each run of equal labels, in order; they sum to
            ``len(labels)``. Empty if ``labels`` is empty.
        """
        if not labels:
            return []

        lengths = []

        current = labels[0]
        run = 1

        for label in labels[1:]:
            if label == current:
                run += 1
            else:
                lengths.append(run)
                run = 1
                current = label

        lengths.append(run)

        return lengths

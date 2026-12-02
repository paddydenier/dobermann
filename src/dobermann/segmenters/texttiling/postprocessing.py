"""Conversion of TextTiling boundaries into segment lengths."""

from abc import ABC, abstractmethod


class BoundaryPostProcessor(ABC):
    """Abstract interface for turning boundaries into segment lengths.

    The last stage of `TextTilingPipeline`. An implementation must implement
    `process`.
    """

    @abstractmethod
    def process(
        self,
        boundaries: list[int],
        n_sentences: int,
    ) -> list[int]:
        """Turn the boundaries into segment lengths.

        Args:
            boundaries: The boundaries found by the `BoundaryDetector`: a
                boundary at index ``i`` lies between sentences ``i`` and
                ``i + 1``.
            n_sentences: The number of sentences that were segmented.

        Returns:
            The number of sentences in each segment, in order.
        """
        ...


class BoundariesToLengthsPostProcessor(BoundaryPostProcessor):
    """Split the sentences at each boundary."""

    def process(
        self,
        boundaries: list[int],
        n_sentences: int,
    ) -> list[int]:
        """Turn the boundaries into segment lengths.

        Each boundary ends a segment after the sentence at its index; the
        last segment runs to the end. The boundaries may be in any order.

        Args:
            boundaries: The boundary indices: a boundary at index ``i`` lies
                between sentences ``i`` and ``i + 1``.
            n_sentences: The number of sentences that were segmented.

        Returns:
            ``len(boundaries) + 1`` segment lengths, in order, that sum to
            ``n_sentences``.
        """
        boundaries = sorted(int(b) for b in boundaries)

        lengths = []
        start = 0

        for b in boundaries:
            end = b + 1
            lengths.append(end - start)
            start = end

        lengths.append(n_sentences - start)

        return lengths

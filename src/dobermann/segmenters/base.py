"""The segmenter interface and the result every segmenter returns."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True, frozen=True)
class SegmentationResult:
    """Result returned by segmenters.

    The segmentation is stored as segment lengths: the sentences are split
    into consecutive segments, and `segment_lengths` gives the number of
    sentences in each of them, in order.

    Attributes:
        segment_lengths:
            Number of sentences in each segment, in order.

        sentences:
            The sentences that were segmented, in order.

        runtime:
            Segmentation runtime in seconds.

        metadata:
            Optional algorithm-specific intermediate values.
    """

    segment_lengths: list[int]
    sentences: list[str]
    runtime: float
    metadata: dict = field(default_factory=dict)

    def iter_spans(self):
        """Iterate over the sentence index span of each segment.

        Yields:
            One ``(start, end)`` tuple per segment, in order, where ``end`` is
            exclusive: ``sentences[start:end]`` are the segment's sentences.
        """
        start = 0

        for length in self.segment_lengths:
            end = start + length
            yield start, end
            start = end

    @property
    def segments(self) -> list[list[str]]:
        """The sentences of each segment, one list per segment, in order."""
        return [self.sentences[start:end] for start, end in self.iter_spans()]


class Segmenter(ABC, Generic[T]):
    """Abstract topic segmentation interface.

    A segmenter splits an ordered input, such as a list of sentences, into
    consecutive topical segments. The type parameter ``T`` is the type of
    input it accepts. An implementation must implement `segment`.
    """

    @abstractmethod
    def segment(self, input: T) -> SegmentationResult:
        """Segment the input into topical regions.

        Args:
            input:
                Input to segment, e.g. an ordered sentence sequence.

        Returns:
            The segmentation result, with the length of each segment, the
            segmented sentences, the runtime and optional metadata.
        """
        ...

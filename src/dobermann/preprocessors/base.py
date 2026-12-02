"""The preprocessor interface."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

T = TypeVar("T")


class Preprocessor(ABC, Generic[T]):
    """Abstract interface for turning a segmenter's input into sentences.

    The facades `TextTiling` and `GraphSeg` pass their input through a
    preprocessor before segmenting it. The type parameter ``T`` is the type
    of input it accepts. An implementation must implement `process`.
    """

    @abstractmethod
    def process(self, input: T) -> list[str]:
        """Turn the input into the sentences to segment.

        Args:
            input: The input given to the segmenter.

        Returns:
            The sentences to segment, in order.
        """
        ...

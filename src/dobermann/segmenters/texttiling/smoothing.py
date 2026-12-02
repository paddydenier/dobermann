"""Smoothing of the TextTiling similarity signal."""

from abc import ABC, abstractmethod

import numpy as np
from scipy.ndimage import uniform_filter1d


class SignalSmoother(ABC):
    """Abstract interface for smoothing the similarity signal.

    Runs after the similarity in `TextTilingPipeline`, before the boundary
    detection. An implementation must implement `smooth` and keep one value
    per adjacent sentence pair.
    """

    @abstractmethod
    def smooth(self, signal: np.ndarray) -> np.ndarray:
        """Smooth the signal.

        Args:
            signal: The similarity signal, one value per adjacent sentence
                pair, as returned by `Similarity.compute`.

        Returns:
            The smoothed signal, with the same length as ``signal``.
        """
        ...


class MovingAverageSmoother(SignalSmoother):
    """Smooth the signal with a moving average.

    Each value is replaced by the mean of the ``window_size`` values around
    it, computed with ``scipy.ndimage.uniform_filter1d``, which reflects the
    signal at its edges.

    Args:
        window_size: Number of values averaged for each output value.
    """

    def __init__(self, window_size: int = 2):
        self.window_size = window_size

    def smooth(self, signal: np.ndarray) -> np.ndarray:
        """Apply the moving average to the signal.

        Args:
            signal: The similarity signal, one value per adjacent sentence
                pair.

        Returns:
            The smoothed signal, with the same length as ``signal``.
        """
        return uniform_filter1d(signal, size=self.window_size)

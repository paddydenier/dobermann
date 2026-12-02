"""Boundary detection in the TextTiling similarity signal."""

from abc import ABC, abstractmethod

import numpy as np
from scipy.signal import find_peaks


class BoundaryDetector(ABC):
    """Abstract interface for finding segment boundaries in the signal.

    Runs on the smoothed similarity signal in `TextTilingPipeline`. An
    implementation must implement `boundaries`.
    """

    @abstractmethod
    def boundaries(self, signal: np.ndarray) -> list[int]:
        """Find the segment boundaries in the signal.

        Args:
            signal: The smoothed similarity signal, one value per adjacent
                sentence pair.

        Returns:
            The indices of the signal where a segment ends. A boundary at
            index ``i`` lies between sentences ``i`` and ``i + 1``.
        """
        ...


class AdaptiveValleyBoundaryDetector(BoundaryDetector):
    """Place boundaries at the deepest valleys of the signal.

    Every local minimum (valley) of the signal gets a depth score: the mean
    of how far the highest value to its left and the highest value to its
    right lie above it. Valleys with a score of at least ``plimit`` are
    candidates. Of those, the ones whose score is at least
    ``mean - alpha * std`` of the candidates' scores become boundaries, so
    the threshold adapts to the signal.

    Args:
        alpha: How many standard deviations below the mean candidate score
            a score may lie and still be a boundary. Larger values keep more
            candidates.
        plimit: Minimum depth score of a candidate valley, in the units of
            the signal.
    """

    def __init__(self, alpha: float = 0.5, plimit: float = 0.1):
        self.alpha = alpha
        self.plimit = plimit

    def boundaries(self, signal: np.ndarray) -> list[int]:
        """Find the valleys of the signal that are deep enough.

        Args:
            signal: The smoothed similarity signal, one value per adjacent
                sentence pair.

        Returns:
            The indices of the selected valleys, in ascending order; empty if
            no valley reaches ``plimit``.
        """
        valleys, _ = find_peaks(-signal)

        candidates = []

        for v in valleys:
            left_peak = np.max(signal[: v + 1])
            right_peak = np.max(signal[v:])

            score = 0.5 * (left_peak + right_peak - 2 * signal[v])

            if score >= self.plimit:
                candidates.append((v, score))

        if not candidates:
            return []

        scores = np.array([score for _, score in candidates])

        mu = np.mean(scores)
        sigma = np.std(scores)

        threshold = mu - self.alpha * sigma

        return [idx for idx, score in candidates if score >= threshold]

from abc import ABC, abstractmethod

import numpy as np
from scipy.ndimage import uniform_filter1d


class SignalSmoother(ABC):
    @abstractmethod
    def smooth(self, signal: np.ndarray) -> np.ndarray: ...


class MovingAverageSmoother(SignalSmoother):
    def __init__(self, window_size: int = 2):
        self.window_size = window_size

    def smooth(self, signal: np.ndarray) -> np.ndarray:
        return uniform_filter1d(signal, size=self.window_size)

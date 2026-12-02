"""TextTiling: segment where the similarity of adjacent sentences drops.

`TextTiling` is the facade; `TextTilingPipeline` runs the stages, and each
stage has a base class to implement your own variant of it.
"""

from .boundaries import AdaptiveValleyBoundaryDetector, BoundaryDetector
from .pipeline import TextTilingPipeline
from .postprocessing import BoundariesToLengthsPostProcessor, BoundaryPostProcessor
from .similarity import CosineSimilarity, Similarity
from .smoothing import MovingAverageSmoother, SignalSmoother
from .texttiling import TextTiling

__all__ = [
    "TextTiling",
    "TextTilingPipeline",
    "Similarity",
    "CosineSimilarity",
    "SignalSmoother",
    "MovingAverageSmoother",
    "BoundaryDetector",
    "AdaptiveValleyBoundaryDetector",
    "BoundaryPostProcessor",
    "BoundariesToLengthsPostProcessor",
]

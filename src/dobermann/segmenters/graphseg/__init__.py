"""GraphSeg: segment by communities in a graph of similar sentences.

`GraphSeg` is the facade; `GraphSegPipeline` runs the stages, and each stage
has a base class to implement your own variant of it.
"""

from .community import CommunityDetector, GreedyModularityCommunityDetector
from .graph import GraphBuilder, WeightedGraphBuilder
from .graphseg import GraphSeg
from .labeling import CommunityLabeler, Labeler
from .pipeline import GraphSegPipeline
from .postprocessing import LabelPostProcessor, LabelsToLengthsPostProcessor
from .similarity import CosineSimilarityMatrix, SimilarityMatrix
from .smoothing import LabelSmoother, MajorityVoteSmoother

__all__ = [
    "GraphSeg",
    "GraphSegPipeline",
    "SimilarityMatrix",
    "CosineSimilarityMatrix",
    "GraphBuilder",
    "WeightedGraphBuilder",
    "CommunityDetector",
    "GreedyModularityCommunityDetector",
    "Labeler",
    "CommunityLabeler",
    "LabelSmoother",
    "MajorityVoteSmoother",
    "LabelPostProcessor",
    "LabelsToLengthsPostProcessor",
]

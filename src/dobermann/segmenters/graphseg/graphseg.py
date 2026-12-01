from dobermann.embeddings import Embedder, SentenceTransformerEmbedder
from dobermann.preprocessors import IdentityPreprocessor, Preprocessor
from dobermann.segmenters.base import SegmentationResult, Segmenter

from .community import GreedyModularityCommunityDetector
from .graph import WeightedGraphBuilder
from .labeling import CommunityLabeler
from .pipeline import GraphSegPipeline
from .postprocessing import LabelsToLengthsPostProcessor
from .similarity import CosineSimilarityMatrix
from .smoothing import MajorityVoteSmoother


class GraphSeg(Segmenter):
    """High-level facade for GraphSeg topic segmentation."""

    def __init__(
        self,
        preprocessor: Preprocessor,
        pipeline: GraphSegPipeline,
    ):
        self.preprocessor = preprocessor
        self.pipeline = pipeline

    @classmethod
    def default(
        cls,
        preprocessor: Preprocessor | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> "GraphSeg":
        """Create GraphSeg with the default pipeline.

        Args:
            preprocessor: Preprocessor applied to the input before
                segmentation. Defaults to `IdentityPreprocessor`.
            embedder: Embedder that turns sentences into vectors. Defaults to
                a new `SentenceTransformerEmbedder.default()`, which loads its
                own model. Passing the same embedder to several segmenters
                shares one model between them.
        """
        if preprocessor is None:
            preprocessor = IdentityPreprocessor()
        if embedder is None:
            embedder = SentenceTransformerEmbedder.default()

        pipeline = GraphSegPipeline(
            embedder=embedder,
            similarity=CosineSimilarityMatrix(),
            graph=WeightedGraphBuilder(),
            community_detector=GreedyModularityCommunityDetector(),
            labeler=CommunityLabeler(),
            smoother=MajorityVoteSmoother(),
            postprocessor=LabelsToLengthsPostProcessor(),
        )

        return cls(
            preprocessor=preprocessor,
            pipeline=pipeline,
        )

    def segment(self, input) -> SegmentationResult:
        sentences = self.preprocessor.process(input)
        return self.pipeline.segment(sentences)

from dobermann.embeddings import Embedder, SentenceTransformerEmbedder
from dobermann.preprocessors import IdentityPreProcessor, PreProcessor
from dobermann.segmenters.base import SegmentationResult, Segmenter

from .community import GreedyModularityCommunityDetector
from .graph import WeightedGraphBuilder
from .labeling import CommunityLabeler
from .pipeline import GraphSegPipeline
from .postprocessor import LabelsToSegmentsPostProcessor
from .similarity_matrix import CosineSimilarityMatrix
from .smoothing import MajorityVoteSmoother


class GraphSeg(Segmenter):
    """High-level facade for GraphSeg topic segmentation."""

    def __init__(
        self,
        input_processor: PreProcessor,
        pipeline: GraphSegPipeline,
    ):
        self.input_processor = input_processor
        self.pipeline = pipeline

    @classmethod
    def default(
        cls,
        input_processor: PreProcessor | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> "GraphSeg":
        """Create GraphSeg with the default pipeline.

        Args:
            input_processor: Preprocessor applied to the input before
                segmentation. Defaults to `IdentityPreProcessor`.
            embedder: Embedder that turns sentences into vectors. Defaults to
                a new `SentenceTransformerEmbedder.default()`, which loads its
                own model. Passing the same embedder to several segmenters
                shares one model between them.
        """
        if input_processor is None:
            input_processor = IdentityPreProcessor()
        if embedder is None:
            embedder = SentenceTransformerEmbedder.default()

        pipeline = GraphSegPipeline(
            embedder=embedder,
            similarity=CosineSimilarityMatrix(),
            graph=WeightedGraphBuilder(),
            community_detector=GreedyModularityCommunityDetector(),
            labeler=CommunityLabeler(),
            smoother=MajorityVoteSmoother(),
            postprocessor=LabelsToSegmentsPostProcessor(),
        )

        return cls(
            input_processor=input_processor,
            pipeline=pipeline,
        )

    def segment(self, input) -> SegmentationResult:
        sentences = self.input_processor.process(input)
        return self.pipeline.segment(sentences)

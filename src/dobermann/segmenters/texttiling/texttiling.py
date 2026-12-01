from dobermann.embeddings import Embedder, SentenceTransformerEmbedder
from dobermann.preprocessors import IdentityPreprocessor, Preprocessor
from dobermann.segmenters.base import SegmentationResult, Segmenter

from .boundaries import AdaptiveValleyBoundaryDetector
from .pipeline import TextTilingPipeline
from .postprocessing import BoundariesToLengthsPostProcessor
from .similarity import CosineSimilarity
from .smoothing import MovingAverageSmoother


class TextTiling(Segmenter):
    """High-level facade for TextTiling topic segmentation."""

    def __init__(
        self,
        preprocessor: Preprocessor,
        pipeline: TextTilingPipeline,
    ):
        self.preprocessor = preprocessor
        self.pipeline = pipeline

    @classmethod
    def default(
        cls,
        preprocessor: Preprocessor | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> "TextTiling":
        """Create TextTiling with the default pipeline.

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

        pipeline = TextTilingPipeline(
            embedder=embedder,
            similarity=CosineSimilarity(),
            smoother=MovingAverageSmoother(),
            boundary_detector=AdaptiveValleyBoundaryDetector(),
            postprocessor=BoundariesToLengthsPostProcessor(),
        )

        return cls(
            preprocessor=preprocessor,
            pipeline=pipeline,
        )

    def segment(self, input) -> SegmentationResult:
        sentences = self.preprocessor.process(input)
        return self.pipeline.segment(sentences)

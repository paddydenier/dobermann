"""The TextTiling facade: preprocessing plus a TextTiling pipeline."""

from dobermann.embedders import Embedder, SentenceTransformerEmbedder
from dobermann.preprocessors import IdentityPreprocessor, Preprocessor
from dobermann.segmenters.base import SegmentationResult, Segmenter

from .boundaries import AdaptiveValleyBoundaryDetector
from .pipeline import TextTilingPipeline
from .postprocessing import BoundariesToLengthsPostProcessor
from .similarity import CosineSimilarity
from .smoothing import MovingAverageSmoother


class TextTiling(Segmenter):
    """High-level facade for TextTiling topic segmentation.

    TextTiling places segment boundaries where the similarity between
    adjacent sentences drops. The facade turns its input into sentences
    with a preprocessor and segments them with a `TextTilingPipeline`.
    Use `default` for the default stages.

    Args:
        preprocessor: Turns the input of `segment` into a list of sentences.
        pipeline: Segments the preprocessed sentences.

    Example:
        >>> from dobermann import Document, TextTiling
        >>> text = "Cats purr. Cats sleep a lot. Python is a language. It has lists."
        >>> document = Document.from_text(text)
        >>> segmenter = TextTiling.default()
        >>> result = segmenter.segment(document.sentences)
        >>> result.segments
    """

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

        Returns:
            A TextTiling segmenter whose pipeline uses `CosineSimilarity`,
            `MovingAverageSmoother`, `AdaptiveValleyBoundaryDetector` and
            `BoundariesToLengthsPostProcessor` with their default parameters.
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
        """Preprocess the input into sentences and segment them.

        Exceptions raised by the preprocessor propagate: the default
        `IdentityPreprocessor` raises `TypeError` if the input is not a list
        of strings and `ValueError` if it is empty.

        Args:
            input: The input to segment, passed to the preprocessor. For the
                default `IdentityPreprocessor`, a non-empty list of sentences.

        Returns:
            The pipeline's segmentation of the preprocessed sentences; see
            `TextTilingPipeline.segment`.
        """
        sentences = self.preprocessor.process(input)
        return self.pipeline.segment(sentences)

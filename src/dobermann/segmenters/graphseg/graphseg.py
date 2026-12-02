"""The GraphSeg facade: preprocessing plus a GraphSeg pipeline."""

from dobermann.embedders import Embedder, SentenceTransformerEmbedder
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
    """High-level facade for GraphSeg topic segmentation.

    GraphSeg builds a graph of similar sentences, groups its nodes into
    communities and turns runs of consecutive sentences with the same
    (smoothed) community label into segments. The facade turns its input
    into sentences with a preprocessor and segments them with a
    `GraphSegPipeline`. Use `default` for the default stages.

    Args:
        preprocessor: Turns the input of `segment` into a list of sentences.
        pipeline: Segments the preprocessed sentences.

    Example:
        >>> from dobermann import Document, GraphSeg
        >>> text = "Cats purr. Cats sleep a lot. Python is a language. It has lists."
        >>> document = Document.from_text(text)
        >>> segmenter = GraphSeg.default()
        >>> result = segmenter.segment(document.sentences)
        >>> result.segments
    """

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

        Returns:
            A GraphSeg segmenter whose pipeline uses `CosineSimilarityMatrix`,
            `WeightedGraphBuilder`, `GreedyModularityCommunityDetector`,
            `CommunityLabeler`, `MajorityVoteSmoother` and
            `LabelsToLengthsPostProcessor` with their default parameters.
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
        """Preprocess the input into sentences and segment them.

        Exceptions raised by the preprocessor propagate: the default
        `IdentityPreprocessor` raises `TypeError` if the input is not a list
        of strings and `ValueError` if it is empty.

        Args:
            input: The input to segment, passed to the preprocessor. For the
                default `IdentityPreprocessor`, a non-empty list of sentences.

        Returns:
            The pipeline's segmentation of the preprocessed sentences; see
            `GraphSegPipeline.segment`.
        """
        sentences = self.preprocessor.process(input)
        return self.pipeline.segment(sentences)

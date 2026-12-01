import logging
import time

from dobermann.embeddings import Embedder
from dobermann.segmenters.base import SegmentationResult, Segmenter

from .boundaries import BoundaryDetector
from .postprocessing import BoundaryPostProcessor
from .similarity import Similarity
from .smoothing import SignalSmoother


class TextTilingPipeline(Segmenter):
    """Embedding-based TextTiling segmentation.

    This segmenter replaces lexical similarity with sentence
    embedding similarity computed from a transformer model.

    Pipeline:
        1. Encode sentences into embeddings
        2. Compute adjacent cosine similarities
        3. Smooth similarity signal
        4. Detect valley boundaries
        5. Convert boundaries into segment lengths

    Args:
        embedder: Embedder that turns sentences into vectors.
        similarity: Similarity between adjacent sentence embeddings.
        smoother: Smoother applied to the similarity signal.
        boundary_detector: Detector that finds boundaries in the smoothed signal.
        postprocessor: Post-processor that turns boundaries into segment
            lengths.
    """

    def __init__(
        self,
        embedder: Embedder,
        similarity: Similarity,
        smoother: SignalSmoother,
        boundary_detector: BoundaryDetector,
        postprocessor: BoundaryPostProcessor,
    ):
        self.embedder = embedder
        self.similarity = similarity
        self.smoother = smoother
        self.boundary_detector = boundary_detector
        self.postprocessor = postprocessor
        from transformers import logging as hf_logging

        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        hf_logging.set_verbosity_error()

    def segment(self, sentences: list[str]) -> SegmentationResult:
        start = time.perf_counter()

        embeddings = self.embedder.embed(sentences)
        similarities = self.similarity.compute(embeddings)
        smoothed = self.smoother.smooth(similarities)
        boundaries = self.boundary_detector.boundaries(smoothed)

        segment_lengths = self.postprocessor.process(boundaries, len(sentences))

        end = time.perf_counter()
        runtime = end - start

        metadata = {
            "embeddings": embeddings,
            "similarities": similarities,
            "smoothed": smoothed,
            "boundaries": boundaries,
        }

        return SegmentationResult(
            segment_lengths=segment_lengths,
            runtime=runtime,
            metadata=metadata,
            sentences=sentences,
        )

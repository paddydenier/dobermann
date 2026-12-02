"""The GraphSeg pipeline that wires the GraphSeg stages together."""

import logging
import time

from dobermann.embedders import Embedder
from dobermann.segmenters.base import SegmentationResult, Segmenter

from .community import CommunityDetector
from .graph import GraphBuilder
from .labeling import Labeler
from .postprocessing import LabelPostProcessor
from .similarity import SimilarityMatrix
from .smoothing import LabelSmoother


class GraphSegPipeline(Segmenter):
    """Improved GraphSeg-style topic segmentation using sentence embeddings.

    `segment` runs the stages in this order:

    1. Encode the sentences into embeddings (``embedder``).
    2. Compute the pairwise sentence similarity matrix (``similarity``).
    3. Build a weighted sentence graph from the matrix (``graph``).
    4. Detect communities in the graph (``community_detector``).
    5. Label each sentence with its community (``labeler``).
    6. Smooth the labels with a window of 2 (``smoother``).
    7. Convert the smoothed labels into segment lengths (``postprocessor``).

    Creating a pipeline sets the ``sentence_transformers`` logger to
    ``ERROR`` and the transformers verbosity to error.

    Args:
        embedder: Embedder that turns sentences into vectors.
        similarity: Similarity matrix of all sentence embeddings.
        graph: Builder of the sentence graph from the similarity matrix.
        community_detector: Detector of communities in the sentence graph.
        labeler: Labeler that turns the communities into one label per
            sentence.
        smoother: Smoother applied to the sentence labels.
        postprocessor: Post-processor that turns the smoothed labels into
            segment lengths.
    """

    def __init__(
        self,
        embedder: Embedder,
        similarity: SimilarityMatrix,
        graph: GraphBuilder,
        community_detector: CommunityDetector,
        labeler: Labeler,
        smoother: LabelSmoother,
        postprocessor: LabelPostProcessor,
    ):
        from transformers import logging as hf_logging

        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        hf_logging.set_verbosity_error()

        self.embedder = embedder
        self.similarity = similarity
        self.graph = graph
        self.community_detector = community_detector
        self.labeler = labeler
        self.smoother = smoother
        self.postprocessor = postprocessor

    def segment(self, sentences: list[str]) -> SegmentationResult:
        """Segment the sentences.

        Args:
            sentences: The sentences to segment, in order.

        Returns:
            The segmentation. Its ``metadata`` holds the intermediate values
            of the stages: ``embeddings`` (from the embedder),
            ``similarity_matrix``, ``graph``, ``communities``, ``labels``
            (one per sentence) and ``smoothed_labels``.
        """
        start = time.perf_counter()

        embeddings = self.embedder.embed(sentences)
        sim_matrix = self.similarity.compute(embeddings)
        graph = self.graph.build(sim_matrix)
        communities = self.community_detector.detect(graph)
        labels = self.labeler.label(communities=communities, n_sentences=len(sentences))
        smoothed_labels = self.smoother.smooth(labels, window=2)

        # TODO: convert to module: "post-processing" -> could be shared for both
        # take some kind of stracture, return segment lengths
        # segment_lengths = self._labels_to_segments(smoothed_labels)
        segment_lengths = self.postprocessor.process(smoothed_labels)

        runtime = time.perf_counter() - start

        metadata = {
            "embeddings": embeddings,
            "similarity_matrix": sim_matrix,
            "graph": graph,
            "communities": communities,
            "labels": labels,
            "smoothed_labels": smoothed_labels,
        }

        return SegmentationResult(
            sentences=sentences,
            segment_lengths=segment_lengths,
            runtime=runtime,
            metadata=metadata,
        )

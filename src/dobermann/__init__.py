"""Discourse segmentation: split texts into consecutive topical segments.

This is the public facing API: the segmenters, their building blocks and the
evaluator. The algorithm stages live in their algorithm package:
`dobermann.segmenters.texttiling` and `dobermann.segmenters.graphseg`.
"""

from .document import Document
from .embedders import Embedder, SentenceTransformerEmbedder
from .evaluators import EvaluationResult, SegmentationEvaluator
from .preprocessors import IdentityPreprocessor, Preprocessor
from .segmenters.base import SegmentationResult, Segmenter
from .segmenters.graphseg import GraphSeg
from .segmenters.texttiling import TextTiling

__all__ = [
    "Document",
    "TextTiling",
    "GraphSeg",
    "Segmenter",
    "SegmentationResult",
    "SegmentationEvaluator",
    "EvaluationResult",
    "Embedder",
    "SentenceTransformerEmbedder",
    "Preprocessor",
    "IdentityPreprocessor",
]

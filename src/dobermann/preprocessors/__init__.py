"""Preprocessors that turn a segmenter's input into sentences."""

from .base import Preprocessor
from .identity import IdentityPreprocessor

__all__ = ["Preprocessor", "IdentityPreprocessor"]

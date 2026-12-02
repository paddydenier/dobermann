"""Documents: texts split into sentences."""

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])(?:[\"']+)?\s+(?=[A-Z0-9])")


@dataclass
class Document:
    """A text as an ordered list of sentences.

    The segmenters segment lists of sentences; a document holds such a list.
    Create one from raw text with `from_text`, or directly from sentences you
    split yourself.

    Args:
        sentences: The sentences of the text, in order.

    Example:
        >>> from dobermann import Document
        >>> document = Document.from_text("Cats purr. Dogs bark.")
        >>> document.sentences
        ['Cats purr.', 'Dogs bark.']
    """

    sentences: list[str]

    @classmethod
    def from_text(cls, text: str) -> "Document":
        """Create a document by splitting a text into sentences.

        The split is rule-based: a sentence ends at ``.``, ``!`` or ``?``
        followed by whitespace and an uppercase letter or a digit. Each
        sentence is stripped of surrounding whitespace, and empty sentences
        are dropped.

        Args:
            text: The text to split.

        Returns:
            A document with the sentences of the text, in order. Empty if the
            text is empty or only whitespace.
        """
        sentences = _split_sentences(text)
        return cls(sentences=sentences)


def _split_sentences(text: str) -> list[str]:
    text = text.strip()

    if not text:
        return []

    return [
        sentence.strip() for sentence in _SENTENCE_END.split(text) if sentence.strip()
    ]

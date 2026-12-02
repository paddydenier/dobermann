"""Documents: texts split into sentences."""

import re
from dataclasses import dataclass

# A sentence ends at ".", "!" or "?", optionally followed by closing quotes.
# The text is cut at the whitespace (the "gap") after it, so the quotes stay
# with their sentence.
_SENTENCE_END = re.compile(r"[.!?][\"']*(?P<gap>\s+)(?=[A-Z0-9])")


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

        The split is rule-based: a sentence ends at ``.``, ``!`` or ``?``,
        optionally followed by closing quotes (``"`` or ``'``), then
        whitespace and an uppercase letter or a digit. Closing quotes stay
        with their sentence. Each sentence is stripped of surrounding
        whitespace, and empty sentences are dropped.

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

    sentences = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        sentences.append(text[start : match.start("gap")])
        start = match.end("gap")
    sentences.append(text[start:])

    return [sentence.strip() for sentence in sentences if sentence.strip()]

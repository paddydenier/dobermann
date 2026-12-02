"""A preprocessor that passes sentences through unchanged."""

from .base import Preprocessor


class IdentityPreprocessor(Preprocessor):
    """Preprocessor for input that already is a list of sentences.

    It checks the input and returns it unchanged. This is the default
    preprocessor of `TextTiling` and `GraphSeg`.
    """

    def process(self, sentences: list[str]) -> list[str]:
        """Check the sentences and return them unchanged.

        Args:
            sentences: The sentences to segment, in order.

        Returns:
            The same list that was passed in.

        Raises:
            TypeError: If ``sentences`` is not a list, or one of its elements
                is not a string.
            ValueError: If ``sentences`` is empty.
        """
        if not isinstance(sentences, list):
            raise TypeError("sentences must be a list of str")

        if not all(isinstance(sentence, str) for sentence in sentences):
            raise TypeError("all elements in sentences must be str")

        if not sentences:
            raise ValueError("sentences must be nonempty")

        return sentences

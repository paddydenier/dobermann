import pytest

from dobermann import Document


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ("Cats purr. Dogs bark.", ["Cats purr.", "Dogs bark."]),
        (
            "Cats purr! Dogs bark? Birds sing. 3 fish swim.",
            ["Cats purr!", "Dogs bark?", "Birds sing.", "3 fish swim."],
        ),
        ("  Cats purr.\n\nDogs bark.  ", ["Cats purr.", "Dogs bark."]),
        ("Cats purr. dogs bark.", ["Cats purr. dogs bark."]),
        ("Cats purr", ["Cats purr"]),
    ],
)
def test_from_text_splits_unquoted_text(text, sentences):
    assert Document.from_text(text).sentences == sentences


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ('He said "Hi." Then left.', ['He said "Hi."', "Then left."]),
        ("He said 'Hi.' Then left.", ["He said 'Hi.'", "Then left."]),
        (
            "She wrote \"he said 'Hi.'\" Then left.",
            ["She wrote \"he said 'Hi.'\"", "Then left."],
        ),
        (
            "She wrote 'he said \"Hi.\"' Then left.",
            ["She wrote 'he said \"Hi.\"'", "Then left."],
        ),
        ('He asked "Why?" Nobody knew.', ['He asked "Why?"', "Nobody knew."]),
        ('He shouted "Stop!" Then ran.', ['He shouted "Stop!"', "Then ran."]),
    ],
)
def test_from_text_keeps_closing_quotes_with_their_sentence(text, sentences):
    assert Document.from_text(text).sentences == sentences


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_from_text_returns_no_sentences_for_empty_text(text):
    assert Document.from_text(text).sentences == []

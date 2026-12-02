import pytest

pytest.importorskip("spacy")

from app.services import preprocessing  # noqa: E402
from app.services.statistics import compute_statistics  # noqa: E402

SAMPLE = (
    "Machine learning is a field of study. It gives computers the ability to learn from data.\n\n"
    "Researchers use many algorithms!  Some are simple; others are complex?\n"
    "This line continues the same paragraph."
)


def test_normalize_collapses_whitespace_and_keeps_punctuation():
    out = preprocessing.normalize_text("Hello,   world!​\r\n\r\n\r\n\r\nNext   paragraph.")
    assert out == "Hello, world!\n\nNext paragraph."


def test_paragraph_detection():
    assert len(preprocessing.split_paragraphs(preprocessing.normalize_text(SAMPLE))) == 2


def test_sentence_segmentation_and_counts():
    pre = preprocessing.process(SAMPLE)
    assert len(pre.sentences) >= 5
    assert pre.sentences[0].text.startswith("Machine learning")
    assert pre.word_count > 20
    assert pre.character_count == len(pre.normalized)


def test_statistics():
    stats = compute_statistics(preprocessing.process(SAMPLE))
    assert stats["paragraph_count"] == 2
    assert stats["total_sentences"] >= 5
    assert stats["average_sentence_length"] > 0


def test_empty_text():
    pre = preprocessing.process("   \n\n  ")
    assert pre.sentences == [] and pre.word_count == 0

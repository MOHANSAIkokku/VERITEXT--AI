"""Text statistics derived from the preprocessing result."""
from __future__ import annotations

from .preprocessing import ProcessedText


def compute_statistics(pre: ProcessedText) -> dict:
    sentence_count = len(pre.sentences)
    avg = round(pre.word_count / sentence_count, 1) if sentence_count else 0.0
    return {
        "total_words": pre.word_count,
        "total_characters": pre.character_count,
        "total_sentences": sentence_count,
        "average_sentence_length": avg,
        "paragraph_count": len(pre.paragraphs),
    }

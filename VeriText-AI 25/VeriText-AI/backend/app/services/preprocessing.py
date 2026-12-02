"""NLP preprocessing with spaCy.

Design notes
------------
* The text is only *normalized* (unicode, whitespace, control characters). Punctuation,
  casing and stop words are deliberately kept because they carry signal for the
  transformer detector.
* Paragraphs are separated by blank lines. A single newline inside a paragraph is treated
  as a soft line wrap (common in PDFs / hard-wrapped TXT files) and becomes a space.
* Sentence segmentation uses a spaCy pipeline. If the configured spaCy model
  (default ``en_core_web_sm``) is not installed, we fall back to a blank English
  tokenizer + rule-based ``sentencizer`` so the app still works.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import List

from ..config import get_settings

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HSPACE_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")

_nlp = None
_nlp_name = "uninitialised"
_nlp_lock = threading.Lock()


@dataclass
class SentenceInfo:
    text: str
    paragraph_index: int
    word_count: int


@dataclass
class ProcessedText:
    normalized: str
    paragraphs: List[str] = field(default_factory=list)
    sentences: List[SentenceInfo] = field(default_factory=list)
    word_count: int = 0
    character_count: int = 0

    @property
    def sentence_texts(self) -> List[str]:
        return [s.text for s in self.sentences]


def normalize_text(text: str) -> str:
    """Unicode / whitespace normalisation that keeps punctuation and casing."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.translate(_ZERO_WIDTH)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = _HSPACE_RE.sub(" ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_nlp():
    """Lazily build (and cache) the spaCy pipeline."""
    global _nlp, _nlp_name
    if _nlp is not None:
        return _nlp
    with _nlp_lock:
        if _nlp is not None:
            return _nlp
        import spacy

        settings = get_settings()
        try:
            nlp = spacy.load(settings.spacy_model, exclude=["ner", "lemmatizer", "attribute_ruler", "tagger"])
            _nlp_name = settings.spacy_model
        except Exception:  # model not installed / incompatible -> rule-based fallback
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            _nlp_name = "blank-en + rule-based sentencizer (install en_core_web_sm for better accuracy)"
        nlp.max_length = max(nlp.max_length, 5_000_000)
        _nlp = nlp
        return _nlp


def spacy_pipeline_name() -> str:
    return _nlp_name


def split_paragraphs(normalized: str) -> List[str]:
    parts = _BLANK_LINES_RE.split(normalized)
    paragraphs = []
    for part in parts:
        flat = re.sub(r"\s*\n\s*", " ", part).strip()
        if flat:
            paragraphs.append(flat)
    return paragraphs


def _count_words(doc) -> int:
    return sum(1 for tok in doc if not (tok.is_punct or tok.is_space))


def process(text: str) -> ProcessedText:
    """Normalise, split into paragraphs and sentences, and count words."""
    normalized = normalize_text(text)
    result = ProcessedText(normalized=normalized, character_count=len(normalized))
    if not normalized:
        return result

    result.paragraphs = split_paragraphs(normalized)
    nlp = get_nlp()
    for p_idx, doc in enumerate(nlp.pipe(result.paragraphs, batch_size=32)):
        for sent in doc.sents:
            stext = sent.text.strip()
            if not stext or not any(ch.isalnum() for ch in stext):
                continue
            wc = _count_words(sent)
            result.sentences.append(SentenceInfo(text=stext, paragraph_index=p_idx, word_count=wc))
        result.word_count += _count_words(doc)
    return result


def segment_sentences(text: str) -> List[str]:
    return process(text).sentence_texts

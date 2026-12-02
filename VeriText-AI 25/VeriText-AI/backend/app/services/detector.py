"""Analysis orchestration: preprocessing -> transformer inference -> statistics -> summary."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from ..config import get_settings
from ..errors import InputError
from ..schemas.response import DISCLAIMER
from . import ml_detector, preprocessing
from .statistics import compute_statistics

RELIABLE_MIN_WORDS = 8     # sentences shorter than this are flagged as low-reliability


def classify(ai_percent: float) -> str:
    s = get_settings()
    if ai_percent >= s.ai_threshold:
        return "Likely AI-generated"
    if ai_percent <= s.human_threshold:
        return "Likely human-written"
    return "Inconclusive"


def confidence_level(confidence: float) -> str:
    if confidence >= 80:
        return "High"
    if confidence >= 60:
        return "Moderate"
    return "Low"


def _pct(x: float) -> float:
    return round(max(0.0, min(1.0, x)) * 100, 1)


def _detector_info(det) -> dict:
    return {"name": det.model_name, "device": det.device, "label_mapping": det.label_mapping}


def _sentence_dict(index: int, text: str, para: int, words: int, ai: float, human: float) -> dict:
    ai_p = _pct(ai)
    return {
        "index": index,
        "sentence": text,
        "paragraph_index": para,
        "word_count": words,
        "ai_probability": ai_p,
        "human_probability": round(100 - ai_p, 1),
        "classification": classify(ai_p),
        "reliable": words >= RELIABLE_MIN_WORDS,
    }


def validate_text(text: str) -> None:
    s = get_settings()
    if text is None or not text.strip():
        raise InputError("Please enter or upload some text to analyze.")
    if len(text) > s.max_input_chars:
        raise InputError(f"The text is too long. The limit is {s.max_input_chars:,} characters.")


def _build_summary(ai_pct: float, label: str, sentences: List[dict], doc_words: int, chunks: int) -> str:
    s = get_settings()
    reliable = [x for x in sentences if x["reliable"]]
    parts = [
        f"The model estimates a {ai_pct:.1f}% probability that this text is AI-generated "
        f"(overall: {label.lower()})."
    ]
    if reliable:
        flagged = sum(1 for x in reliable if x["ai_probability"] >= s.ai_threshold)
        human_like = sum(1 for x in reliable if x["ai_probability"] <= s.human_threshold)
        parts.append(
            f"Of {len(reliable)} sentences long enough to score reliably, {flagged} scored as likely AI "
            f"and {human_like} as likely human."
        )
        frac = flagged / len(reliable)
        if len(reliable) >= 4 and 0.2 <= frac <= 0.8:
            parts.append("Sentence scores are mixed, which can indicate edited or mixed-origin writing.")
    if chunks > 1:
        parts.append(f"The document was analysed in {chunks} chunks and the results were combined.")
    if doc_words < get_settings().short_text_warning_words:
        parts.append("The text is short, so the estimate is less reliable.")
    parts.append("Treat this as a model estimate, not proof of authorship.")
    return " ".join(parts)


def analyze_text(text: str, filename: Optional[str] = None) -> dict:
    """Run the full pipeline and return a dict matching ``AnalysisResponse``."""
    s = get_settings()
    validate_text(text)
    pre = preprocessing.process(text)

    if pre.word_count < s.min_words or not pre.sentences:
        raise InputError(
            f"The text is too short to analyze. Please provide at least {s.min_words} words "
            f"(found {pre.word_count})."
        )

    det = ml_detector.get_detector()
    warnings: List[str] = []

    # document level
    doc_pred = det.predict_document(pre.sentence_texts)
    ai_pct = _pct(doc_pred.ai)
    human_pct = round(100 - ai_pct, 1)
    confidence = max(ai_pct, human_pct)
    label = classify(ai_pct)

    # sentence level (capped for performance)
    scored = pre.sentences[: s.max_sentences]
    if len(pre.sentences) > len(scored):
        warnings.append(
            f"Only the first {len(scored)} of {len(pre.sentences)} sentences were scored individually."
        )
    sent_preds = det.predict_texts([x.text for x in scored])
    sentence_results = [
        _sentence_dict(i, x.text, x.paragraph_index, x.word_count, a, h)
        for i, (x, (a, h)) in enumerate(zip(scored, sent_preds))
    ]

    if pre.word_count < s.short_text_warning_words:
        warnings.append(
            f"Short text ({pre.word_count} words): detection is much less reliable below ~{s.short_text_warning_words} words."
        )
    warnings.append("Sentence-level scores use one sentence of context and are less reliable than the document score.")

    stats = compute_statistics(pre)
    return {
        "success": True,
        "analysis_id": uuid.uuid4().hex[:12],
        "analyzed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "document": {
            "filename": filename,
            "word_count": pre.word_count,
            "character_count": pre.character_count,
            "sentence_count": len(pre.sentences),
        },
        "prediction": {
            "classification": label,
            "ai_probability": ai_pct,
            "human_probability": human_pct,
            "confidence": confidence,
            "confidence_level": confidence_level(confidence),
            "chunks_analyzed": len(doc_pred.chunks),
            "aggregation": ml_detector.AGGREGATION_METHOD,
        },
        "sentence_analysis": sentence_results,
        "sentences_analyzed": len(sentence_results),
        "statistics": stats,
        "summary": _build_summary(ai_pct, label, sentence_results, pre.word_count, len(doc_pred.chunks)),
        "warnings": warnings,
        "detector": _detector_info(det),
        "disclaimer": DISCLAIMER,
    }


def analyze_sentences(sentences: Optional[List[str]], text: Optional[str]) -> dict:
    """Score individual sentences (provided directly or segmented from ``text``)."""
    s = get_settings()
    items: List[dict] = []
    if sentences:
        for raw in sentences:
            norm = preprocessing.normalize_text(raw)
            if norm:
                items.append({"text": norm[:2000], "para": 0, "words": len(norm.split())})
    elif text and text.strip():
        validate_text(text)
        pre = preprocessing.process(text)
        items = [{"text": x.text, "para": x.paragraph_index, "words": x.word_count} for x in pre.sentences]
    if not items:
        raise InputError("Provide a non-empty 'sentences' list or 'text'.")
    if len(items) > s.max_sentences:
        raise InputError(f"Too many sentences. The limit per request is {s.max_sentences}.")

    det = ml_detector.get_detector()
    preds = det.predict_texts([i["text"] for i in items])
    results = [
        _sentence_dict(idx, it["text"], it["para"], it["words"], a, h)
        for idx, (it, (a, h)) in enumerate(zip(items, preds))
    ]
    return {"success": True, "sentences": results, "detector": _detector_info(det), "disclaimer": DISCLAIMER}

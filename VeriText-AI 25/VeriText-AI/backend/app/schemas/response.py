"""Pydantic response schemas. All numeric values come from real model inference."""
from typing import Dict, List, Optional

from pydantic import BaseModel

DISCLAIMER = (
    "This result is an estimate from an AI detection model and is not proof of authorship. "
    "Detectors can produce false positives and false negatives, especially for short, edited, "
    "translated, or mixed-origin text."
)


class DocumentInfo(BaseModel):
    filename: Optional[str] = None
    word_count: int
    character_count: int
    sentence_count: int


class Prediction(BaseModel):
    classification: str
    ai_probability: float
    human_probability: float
    confidence: float
    confidence_level: str
    chunks_analyzed: int
    aggregation: str


class SentenceResult(BaseModel):
    index: int
    sentence: str
    paragraph_index: int = 0
    word_count: int = 0
    ai_probability: float
    human_probability: float
    classification: str
    reliable: bool = True


class Statistics(BaseModel):
    total_words: int
    total_characters: int
    total_sentences: int
    average_sentence_length: float
    paragraph_count: int


class DetectorInfo(BaseModel):
    name: str
    device: str
    label_mapping: Dict[str, str]


class AnalysisResponse(BaseModel):
    success: bool = True
    analysis_id: Optional[str] = None
    analyzed_at: str
    document: DocumentInfo
    prediction: Prediction
    sentence_analysis: List[SentenceResult]
    sentences_analyzed: int
    statistics: Statistics
    summary: str
    warnings: List[str] = []
    detector: DetectorInfo
    disclaimer: str = DISCLAIMER


class SentenceResponse(BaseModel):
    success: bool = True
    sentences: List[SentenceResult]
    detector: DetectorInfo
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: str                       # ok | degraded
    app: str
    version: str
    model_name: str
    model_status: str                 # idle | loading | ready | error
    model_loaded: bool
    model_error: Optional[str] = None
    device: Optional[str] = None
    spacy_pipeline: str


class HistoryRecord(BaseModel):
    analysis_id: str
    document_name: Optional[str] = None
    analyzed_at: str
    word_count: int
    ai_probability: float
    human_probability: float
    classification: str
    confidence: float = 0.0


class HistoryList(BaseModel):
    success: bool = True
    records: List[HistoryRecord]
    total: int

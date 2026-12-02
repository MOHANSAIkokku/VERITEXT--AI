"""REST API routes."""
from __future__ import annotations

import re

from fastapi import APIRouter, File, Query, Response, UploadFile

from ..config import get_settings
from ..errors import FileTooLargeError, InputError, NotFoundError
from ..schemas.request import SentenceRequest, TextRequest
from ..schemas.response import (
    DISCLAIMER, AnalysisResponse, HealthResponse, HistoryList, SentenceResponse,
)
from ..services import detector, history, ml_detector, parser, preprocessing
from ..services.report import build_report

router = APIRouter(prefix="/api")


def _safe_history_save(result: dict) -> None:
    try:
        history.save_analysis(result)
    except Exception:  # history must never break an analysis
        pass


@router.get("/health", response_model=HealthResponse)
def health(load: bool = Query(False, description="Trigger model loading now")):
    settings = get_settings()
    det = ml_detector.get_detector()
    if load and not det.loaded:
        try:
            det.load()
        except Exception:
            pass  # status/error are reported below
    return HealthResponse(
        status="ok" if det.status != "error" else "degraded",
        app=settings.app_name,
        version=settings.app_version,
        model_name=det.model_name,
        model_status=det.status,
        model_loaded=det.loaded,
        model_error=det.error,
        device=det.device if det.loaded else None,
        spacy_pipeline=preprocessing.spacy_pipeline_name(),
    )


@router.post("/analyze/text", response_model=AnalysisResponse)
def analyze_text(req: TextRequest):
    name = parser.sanitize_filename(req.filename) if req.filename else None
    result = detector.analyze_text(req.text, filename=name)
    _safe_history_save(result)
    return result


@router.post("/analyze/file", response_model=AnalysisResponse)
def analyze_file(file: UploadFile = File(...)):
    settings = get_settings()
    filename = parser.sanitize_filename(file.filename)
    data = file.file.read(settings.max_upload_bytes + 1)   # bounded read
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError(f"File is too large. The maximum size is {settings.max_upload_mb} MB.")
    text = parser.extract_text(filename, file.content_type, data)
    del data                                               # nothing is persisted
    result = detector.analyze_text(text, filename=filename)
    _safe_history_save(result)
    return result


@router.post("/analyze/sentence", response_model=SentenceResponse)
def analyze_sentence(req: SentenceRequest):
    return detector.analyze_sentences(req.sentences, req.text)


@router.post("/report")
def report(result: AnalysisResponse):
    pdf = build_report(result.model_dump())
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="veritext-report-{result.analysis_id or "analysis"}.pdf"'},
    )


# ------------------------------------------------------------------ history
@router.get("/history", response_model=HistoryList)
def list_history(limit: int = Query(200, ge=1, le=1000)):
    records = history.list_analyses(limit)
    return {"success": True, "records": records, "total": len(records)}


_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_id(analysis_id: str) -> str:
    if not _ID_RE.match(analysis_id):
        raise InputError("Invalid analysis id.")
    return analysis_id


@router.get("/history/{analysis_id}/report")
def history_report(analysis_id: str):
    rec = history.get_analysis(_check_id(analysis_id))
    if not rec:
        raise NotFoundError("That history record no longer exists.")
    data = {
        "analysis_id": rec["analysis_id"],
        "analyzed_at": rec["analyzed_at"],
        "document": {"filename": rec["document_name"], "word_count": rec["word_count"]},
        "prediction": {
            "classification": rec["classification"],
            "ai_probability": rec["ai_probability"],
            "human_probability": rec["human_probability"],
            "confidence": rec["confidence"],
        },
        "statistics": {"total_words": rec["word_count"]},
        "sentence_analysis": [],
        "summary": "",
        "disclaimer": DISCLAIMER,
        "detector": {"name": get_settings().model_name},
    }
    return Response(
        content=build_report(data),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="veritext-report-{rec["analysis_id"]}.pdf"'},
    )


@router.delete("/history/{analysis_id}")
def delete_history_item(analysis_id: str):
    if not history.delete_analysis(_check_id(analysis_id)):
        raise NotFoundError("That history record no longer exists.")
    return {"success": True}


@router.delete("/history")
def clear_history():
    return {"success": True, "deleted": history.clear_history()}

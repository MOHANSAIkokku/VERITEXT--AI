"""VeriText AI - FastAPI application entry point.
Run from the `backend/` folder:  uvicorn app.main:app --reload
"""
from __future__ import annotations
import logging
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .api.routes import router
from .config import get_settings
from .errors import VeriTextError
from .services import history, ml_detector
logger = logging.getLogger("veritext")
logging.basicConfig(level=logging.INFO)
settings = get_settings()
def _preload_model() -> None:
    try:
        logger.info("Loading model %s (first run downloads it) ...", settings.model_name)
        ml_detector.get_detector().load()
        logger.info("Model ready.")
    except Exception as exc:  # reported through /api/health
        logger.error("Model failed to load: %s", exc)
@asynccontextmanager
async def lifespan(app: FastAPI):
    history.init_db()
    if settings.preload_model:
        threading.Thread(target=_preload_model, daemon=True, name="model-preload").start()
    yield
app = FastAPI(
    title="VeriText AI API",
    version=settings.app_version,
    description="AI-generated text detection using a Hugging Face RoBERTa classifier.",
    lifespan=lifespan,
)
MAX_BODY_BYTES = settings.max_upload_bytes + 1024 * 1024   # file + multipart overhead
MAX_JSON_BYTES = settings.max_input_chars * 4 + 4096       # worst-case UTF-8 + JSON escaping margin
def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"success": False, "error": {"code": code, "message": message}})
@app.middleware("http")
async def catch_all_errors(request: Request, call_next):
    """Innermost middleware: turn any crash into a JSON 500 that still passes through CORS."""
    try:
        return await call_next(request)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error on %s: %s", request.url.path, exc)
        return _error(500, "internal_error", f"Server error: {type(exc).__name__}: {str(exc)[:300]}")
@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    length = request.headers.get("content-length")
    if length and length.isdigit():
        is_upload = request.url.path.endswith("/analyze/file")
        limit = MAX_BODY_BYTES if is_upload else max(MAX_JSON_BYTES, MAX_BODY_BYTES)
        if int(length) > limit:
            return _error(413, "payload_too_large", "The request is too large.")
    return await call_next(request)
@app.exception_handler(VeriTextError)
async def veritext_error_handler(_: Request, exc: VeriTextError):
    return _error(exc.status_code, exc.code, exc.message)
@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    return _error(422, "validation_error", "The request was malformed. Please check the submitted data.")
@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return _error(500, "internal_error", "An unexpected server error occurred. Please try again.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)
# CORS is added last on purpose: the last middleware added is the outermost, so every
# response (including errors) gets CORS headers.
app.include_router(router)
@app.get("/")
def root():
    return {"app": settings.app_name, "docs": "/docs", "health": "/api/health"}
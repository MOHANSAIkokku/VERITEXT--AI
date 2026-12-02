"""Central configuration. Every value can be overridden with an environment
variable (or a `.env` file inside `backend/`). No secrets are hard-coded."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]      # .../backend
PROJECT_ROOT = BASE_DIR.parent                       # .../VeriText-AI

load_dotenv(BASE_DIR / ".env")


def _str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _opt_int(name: str) -> Optional[int]:
    raw = os.getenv(name, "").strip()
    if raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str

    # model
    model_name: str
    device: str                 # auto | cpu | cuda | mps
    batch_size: int
    preload_model: bool
    human_label_index: Optional[int]   # optional manual override of label mapping
    ai_label_index: Optional[int]

    # NLP
    spacy_model: str

    # input limits
    min_words: int              # hard minimum (below this -> error)
    short_text_warning_words: int
    max_input_chars: int
    max_sentences: int          # max sentences scored individually
    max_upload_mb: int
    max_pdf_pages: int

    # classification thresholds (percent AI probability)
    ai_threshold: float
    human_threshold: float

    # web
    allowed_origins: list[str]

    # history
    history_enabled: bool
    db_path: Path

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        app_name="VeriText AI",
        app_version="1.0.0",
        model_name=_str("MODEL_NAME", "Hello-SimpleAI/chatgpt-detector-roberta"),
        device=_str("DEVICE", "auto"),
        batch_size=max(1, _int("BATCH_SIZE", 16)),
        preload_model=_bool("PRELOAD_MODEL", True),
        human_label_index=_opt_int("HUMAN_LABEL_INDEX"),
        ai_label_index=_opt_int("AI_LABEL_INDEX"),
        spacy_model=_str("SPACY_MODEL", "en_core_web_sm"),
        min_words=max(1, _int("MIN_WORDS", 10)),
        short_text_warning_words=_int("SHORT_TEXT_WARNING_WORDS", 50),
        max_input_chars=_int("MAX_INPUT_CHARS", 200_000),
        max_sentences=_int("MAX_SENTENCES", 400),
        max_upload_mb=_int("MAX_UPLOAD_MB", 10),
        max_pdf_pages=_int("MAX_PDF_PAGES", 200),
        ai_threshold=_float("AI_THRESHOLD", 60.0),
        human_threshold=_float("HUMAN_THRESHOLD", 40.0),
        allowed_origins=_list(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080",
        ),
        history_enabled=_bool("HISTORY_ENABLED", True),
        db_path=Path(_str("DB_PATH", str(PROJECT_ROOT / "data" / "history.db"))),
    )

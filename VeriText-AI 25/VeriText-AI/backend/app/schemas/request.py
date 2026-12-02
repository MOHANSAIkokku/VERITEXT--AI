"""Request schemas. Length rules are enforced in the service layer so users get
friendly messages instead of raw validation output."""
from typing import List, Optional

from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., description="Text to analyze")
    filename: Optional[str] = Field(None, max_length=200, description="Optional label shown in results/history")


class SentenceRequest(BaseModel):
    sentences: Optional[List[str]] = Field(None, description="Sentences to score individually")
    text: Optional[str] = Field(None, description="Alternative: raw text that will be sentence-segmented")

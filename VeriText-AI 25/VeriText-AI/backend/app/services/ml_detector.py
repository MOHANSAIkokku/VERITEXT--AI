"""Hugging Face transformer detector (Hello-SimpleAI/chatgpt-detector-roberta).

* Loads the model with ``AutoTokenizer`` / ``AutoModelForSequenceClassification`` (PyTorch).
* Never assumes label order: the Human and ChatGPT class indices are resolved from
  ``model.config.id2label`` (see :func:`resolve_label_indices`).
* Probabilities come from a softmax over the logits.
* If the model cannot be downloaded or loaded, a ``ModelUnavailableError`` is raised.
  No fabricated predictions are ever returned.

Long-document method (documented aggregation)
---------------------------------------------
The document is split on sentence boundaries into chunks that fit inside the model's
context window (512 tokens including special tokens). A single sentence longer than a chunk
is split by token windows. Each chunk is classified independently and the document-level
probability is the **token-count-weighted mean** of the chunk probabilities, so longer
chunks influence the result proportionally more.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..config import Settings, get_settings
from ..errors import ModelUnavailableError

AGGREGATION_METHOD = "token-weighted mean of per-chunk softmax probabilities"

_AI_TOKENS = {"chatgpt", "gpt", "ai", "fake", "machine", "generated", "bot", "llm", "synthetic"}
_HUMAN_TOKENS = {"human", "real", "person", "original", "genuine"}


def resolve_label_indices(
    id2label: Dict,
    human_override: Optional[int] = None,
    ai_override: Optional[int] = None,
) -> Tuple[int, int]:
    """Return ``(human_index, ai_index)`` by inspecting the model's label names.

    Raises ``ModelUnavailableError`` when the mapping is ambiguous (e.g. generic
    ``LABEL_0`` / ``LABEL_1``) unless both overrides are supplied.
    """
    names = {int(k): str(v) for k, v in id2label.items()}

    if human_override is not None and ai_override is not None:
        if human_override == ai_override or human_override not in names or ai_override not in names:
            raise ModelUnavailableError("HUMAN_LABEL_INDEX / AI_LABEL_INDEX overrides are invalid for this model.")
        return human_override, ai_override

    if len(names) != 2:
        raise ModelUnavailableError(
            f"Expected a binary classifier but the model has {len(names)} labels: {names}."
        )

    human_idx, ai_idx = None, None
    for idx, name in names.items():
        tokens = set(re.split(r"[^a-z0-9]+", name.lower()))
        is_human = bool(tokens & _HUMAN_TOKENS)
        is_ai = bool(tokens & _AI_TOKENS)
        if is_human and not is_ai:
            human_idx = idx
        elif is_ai and not is_human:
            ai_idx = idx

    if human_idx is None or ai_idx is None or human_idx == ai_idx:
        raise ModelUnavailableError(
            f"Could not determine which model label is 'Human' and which is 'AI' from {names}. "
            "Set HUMAN_LABEL_INDEX and AI_LABEL_INDEX in your .env file."
        )
    return human_idx, ai_idx


@dataclass
class ChunkResult:
    text: str
    tokens: int
    ai: float       # 0..1
    human: float    # 0..1


@dataclass
class DocumentPrediction:
    ai: float       # 0..1
    human: float    # 0..1
    chunks: List[ChunkResult]


class TransformerDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self.device = "cpu"
        self.max_length = 512
        self.human_idx: Optional[int] = None
        self.ai_idx: Optional[int] = None
        self.label_mapping: Dict[str, str] = {}
        self.status = "idle"            # idle | loading | ready | error
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ loading
    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self.status = "loading"
            self.error = None
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                self._fail(f"Missing dependency: {exc}. Run `pip install -r requirements.txt`.", exc)

            try:
                tokenizer = AutoTokenizer.from_pretrained(self.settings.model_name)
                model = AutoModelForSequenceClassification.from_pretrained(self.settings.model_name)
            except Exception as exc:
                self._fail(
                    f"Could not download or load model '{self.settings.model_name}' "
                    f"({type(exc).__name__}). Check your internet connection and try again.",
                    exc,
                )

            try:
                human_idx, ai_idx = resolve_label_indices(
                    model.config.id2label, self.settings.human_label_index, self.settings.ai_label_index
                )
            except ModelUnavailableError as exc:
                self._fail(exc.message, exc)

            device = self._pick_device(torch)
            model.to(device)
            model.eval()

            max_len = min(
                int(getattr(tokenizer, "model_max_length", 512) or 512),
                int(getattr(model.config, "max_position_embeddings", 514)) - 2,
                512,
            )

            self._torch, self._tokenizer, self._model = torch, tokenizer, model
            self.device = device
            self.max_length = max_len
            self.human_idx, self.ai_idx = human_idx, ai_idx
            self.label_mapping = {
                "human": str(model.config.id2label[human_idx]),
                "ai": str(model.config.id2label[ai_idx]),
            }
            self.status = "ready"

    def _fail(self, message: str, exc: Exception):
        self.status = "error"
        self.error = message
        raise ModelUnavailableError(message) from exc

    def _pick_device(self, torch) -> str:
        want = self.settings.device.lower()
        if want == "cpu":
            return "cpu"
        if want in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
        if want in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # ---------------------------------------------------------------- inference
    def predict_texts(self, texts: List[str]) -> List[Tuple[float, float]]:
        """Return ``(ai_probability, human_probability)`` in 0..1 for each text."""
        if not texts:
            return []
        self.load()
        torch = self._torch
        results: List[Optional[Tuple[float, float]]] = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        bs = self.settings.batch_size
        try:
            with torch.inference_mode():
                for start in range(0, len(order), bs):
                    idx = order[start:start + bs]
                    batch = [texts[i] for i in idx]
                    enc = self._tokenizer(
                        batch, truncation=True, max_length=self.max_length,
                        padding=True, return_tensors="pt",
                    ).to(self.device)
                    logits = self._model(**enc).logits
                    probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                    for i, p in zip(idx, probs):
                        results[i] = (float(p[self.ai_idx]), float(p[self.human_idx]))
        except ModelUnavailableError:
            raise
        except Exception as exc:
            raise ModelUnavailableError(f"Model inference failed ({type(exc).__name__}).") from exc
        return results  # type: ignore[return-value]

    def build_chunks(self, sentences: List[str]) -> List[Tuple[str, int]]:
        """Greedy sentence packing into chunks that fit the model context window."""
        self.load()
        tok = self._tokenizer
        budget = self.max_length - tok.num_special_tokens_to_add(pair=False) - 2  # small safety margin
        ids = tok(sentences, add_special_tokens=False)["input_ids"]

        chunks: List[Tuple[str, int]] = []
        current: List[str] = []
        current_tokens = 0

        def flush():
            nonlocal current, current_tokens
            if current:
                chunks.append((" ".join(current), current_tokens))
                current, current_tokens = [], 0

        for sentence, sid in zip(sentences, ids):
            n = len(sid) + 1
            if n > budget:  # a single very long "sentence": split by token windows
                flush()
                for s in range(0, len(sid), budget):
                    piece = sid[s:s + budget]
                    chunks.append((tok.decode(piece).strip(), len(piece)))
                continue
            if current_tokens + n > budget:
                flush()
            current.append(sentence)
            current_tokens += n
        flush()
        return [c for c in chunks if c[0]]

    def predict_document(self, sentences: List[str]) -> DocumentPrediction:
        chunks = self.build_chunks(sentences)
        if not chunks:
            raise ModelUnavailableError("No analysable text chunks were produced.")
        preds = self.predict_texts([c[0] for c in chunks])
        results = [ChunkResult(text=t, tokens=n, ai=a, human=h) for (t, n), (a, h) in zip(chunks, preds)]
        total = sum(c.tokens for c in results) or 1
        ai = sum(c.ai * c.tokens for c in results) / total
        human = sum(c.human * c.tokens for c in results) / total
        return DocumentPrediction(ai=ai, human=human, chunks=results)


_detector: Optional[TransformerDetector] = None
_detector_lock = threading.Lock()


def get_detector() -> TransformerDetector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = TransformerDetector(get_settings())
    return _detector

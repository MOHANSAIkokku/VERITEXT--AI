"""API tests.

Plumbing tests (validation, error handling, response shape, history, reports) use a small
STUB detector injected with monkeypatch so they run without downloading the model. The stub
exists only inside this test module; the application itself never fabricates predictions.
"""
import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("spacy")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.errors import ModelUnavailableError  # noqa: E402
from app.main import app  # noqa: E402
from app.services import ml_detector  # noqa: E402

LONG_TEXT = ("Neural networks learn patterns from large amounts of data. "
             "They are widely used in vision, language and speech tasks. ") * 8


class StubDetector:
    model_name = "stub-model (tests only)"
    device = "cpu"
    label_mapping = {"human": "Human", "ai": "ChatGPT"}
    status = "ready"
    error = None
    loaded = True
    max_length = 512

    def load(self): pass

    def predict_texts(self, texts):
        return [(0.8, 0.2) for _ in texts]

    def predict_document(self, sentences):
        chunk = ml_detector.ChunkResult(text=" ".join(sentences), tokens=100, ai=0.8, human=0.2)
        return ml_detector.DocumentPrediction(ai=0.8, human=0.2, chunks=[chunk])


class BrokenDetector(StubDetector):
    status = "error"
    loaded = False

    def predict_document(self, sentences):
        raise ModelUnavailableError("Could not download or load model 'x' (OSError).")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(ml_detector, "get_detector", lambda: StubDetector())
    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_analyze_text_response_shape(client):
    r = client.post("/api/analyze/text", json={"text": LONG_TEXT})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"] is True
    assert body["prediction"]["classification"] == "Likely AI-generated"
    assert abs(body["prediction"]["ai_probability"] + body["prediction"]["human_probability"] - 100) < 0.11
    assert len(body["sentence_analysis"]) == body["statistics"]["total_sentences"]
    assert "not proof of authorship" in body["disclaimer"]


def test_empty_text_rejected(client):
    r = client.post("/api/analyze/text", json={"text": "   "})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_input"


def test_short_text_rejected(client):
    r = client.post("/api/analyze/text", json={"text": "Too short."})
    assert r.status_code == 400
    assert "too short" in r.json()["error"]["message"].lower()


def test_malformed_request(client):
    assert client.post("/api/analyze/text", json={"nope": 1}).status_code == 422


def test_oversized_input_rejected(client):
    r = client.post("/api/analyze/text", json={"text": "word " * 60_000})
    assert r.status_code == 400


def test_file_txt_ok(client):
    r = client.post("/api/analyze/file", files={"file": ("sample.txt", LONG_TEXT.encode(), "text/plain")})
    assert r.status_code == 200, r.text
    assert r.json()["document"]["filename"] == "sample.txt"


def test_unsupported_extension(client):
    r = client.post("/api/analyze/file", files={"file": ("evil.exe", b"MZ....", "application/octet-stream")})
    assert r.status_code == 415


def test_mime_extension_mismatch(client):
    r = client.post("/api/analyze/file", files={"file": ("a.txt", b"hello world", "image/png")})
    assert r.status_code == 415


def test_corrupted_pdf_and_docx(client):
    r = client.post("/api/analyze/file", files={"file": ("a.pdf", b"not really a pdf", "application/pdf")})
    assert r.status_code == 422
    r = client.post("/api/analyze/file", files={"file": ("a.docx", b"PK\x03\x04 garbage", "application/octet-stream")})
    assert r.status_code == 422


def test_empty_file(client):
    r = client.post("/api/analyze/file", files={"file": ("a.txt", b"", "text/plain")})
    assert r.status_code == 422


def test_sentence_endpoint(client):
    r = client.post("/api/analyze/sentence", json={"sentences": ["This is one sentence.", "Here is another one."]})
    assert r.status_code == 200
    assert len(r.json()["sentences"]) == 2
    assert client.post("/api/analyze/sentence", json={}).status_code == 400


def test_long_document(client):
    r = client.post("/api/analyze/text", json={"text": LONG_TEXT * 30})
    assert r.status_code == 200


def test_model_failure_returns_503_not_fake_result(monkeypatch):
    monkeypatch.setattr(ml_detector, "get_detector", lambda: BrokenDetector())
    r = TestClient(app).post("/api/analyze/text", json={"text": LONG_TEXT})
    assert r.status_code == 503
    body = r.json()
    assert body["success"] is False and "prediction" not in body
    assert body["error"]["code"] == "model_unavailable"


def test_report_pdf_and_history_roundtrip(client):
    result = client.post("/api/analyze/text", json={"text": LONG_TEXT, "filename": "essay.txt"}).json()

    pdf = client.post("/api/report", json=result)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")

    hist = client.get("/api/history").json()
    assert any(rec["analysis_id"] == result["analysis_id"] for rec in hist["records"])
    assert "text" not in hist["records"][0]            # full text is never stored

    rep = client.get(f"/api/history/{result['analysis_id']}/report")
    assert rep.status_code == 200 and rep.content.startswith(b"%PDF")

    assert client.delete(f"/api/history/{result['analysis_id']}").status_code == 200
    assert client.delete(f"/api/history/{result['analysis_id']}").status_code == 404

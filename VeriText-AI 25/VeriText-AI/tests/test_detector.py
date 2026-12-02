"""Detector tests.

* Label-mapping tests need no model download.
* Real-inference tests are skipped unless RUN_MODEL_TESTS=1 (they download ~500 MB on first run).
"""
import os

import pytest

from app.errors import ModelUnavailableError
from app.services.ml_detector import resolve_label_indices


def test_label_mapping_standard_order():
    assert resolve_label_indices({0: "Human", 1: "ChatGPT"}) == (0, 1)


def test_label_mapping_does_not_assume_order():
    assert resolve_label_indices({0: "ChatGPT", 1: "Human"}) == (1, 0)
    assert resolve_label_indices({"0": "AI-generated", "1": "Human-written"}) == (1, 0)


def test_generic_labels_are_rejected_without_override():
    with pytest.raises(ModelUnavailableError):
        resolve_label_indices({0: "LABEL_0", 1: "LABEL_1"})


def test_generic_labels_accepted_with_explicit_override():
    assert resolve_label_indices({0: "LABEL_0", 1: "LABEL_1"}, human_override=1, ai_override=0) == (1, 0)


def test_non_binary_model_rejected():
    with pytest.raises(ModelUnavailableError):
        resolve_label_indices({0: "a", 1: "b", 2: "c"})


requires_model = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run real model inference")

HUMAN = ("honestly i dunno, my cat knocked the plant off the shelf again last night and i spent like an hour "
         "picking dirt out of the carpet. never buying a fern again lol.")
AI = ("Artificial intelligence is a transformative technology that has the potential to revolutionize numerous "
      "industries. It is important to note that responsible development requires careful consideration of "
      "ethical implications, transparency, and accountability.")


@requires_model
def test_probabilities_are_valid_and_sum_to_one():
    from app.services.ml_detector import get_detector
    det = get_detector()
    for ai, human in det.predict_texts([HUMAN, AI]):
        assert 0.0 <= ai <= 1.0 and 0.0 <= human <= 1.0
        assert abs(ai + human - 1.0) < 1e-4


@requires_model
def test_label_mapping_on_real_model():
    from app.services.ml_detector import get_detector
    det = get_detector(); det.load()
    assert det.human_idx != det.ai_idx
    assert "human" in det.label_mapping["human"].lower()


@requires_model
def test_human_and_ai_examples_are_ordered_sensibly():
    """Not a guarantee of accuracy - a smoke test that the AI-style sample scores higher than the casual one."""
    from app.services.ml_detector import get_detector
    (h_ai, _), (a_ai, _) = get_detector().predict_texts([HUMAN, AI])
    assert a_ai > h_ai


@requires_model
def test_long_document_is_chunked():
    from app.services.ml_detector import get_detector
    det = get_detector()
    sentences = [AI] * 120
    pred = det.predict_document(sentences)
    assert len(pred.chunks) > 1
    assert all(c.tokens <= det.max_length for c in pred.chunks)
    assert abs(pred.ai + pred.human - 1.0) < 1e-4


@requires_model
def test_mixed_origin_document_returns_valid_probability():
    from app.services.ml_detector import get_detector
    pred = get_detector().predict_document([HUMAN, AI, HUMAN, AI])
    assert 0.0 <= pred.ai <= 1.0

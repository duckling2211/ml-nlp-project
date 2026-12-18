"""Bounded serving contracts; all model inference here uses synthetic doubles."""

import csv
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas import MAX_CSV_BYTES
from tests.test_inference_contract import contract, make_hub, FakeLinear


@pytest.fixture
def serving(tmp_path, contract):
    calls = {"load": 0, "predict": 0, "explain": 0}
    class CountingLinear(FakeLinear):
        def predict_proba(self, texts):
            calls["predict"] += 1
            return super().predict_proba(texts)
    def load(*_):
        calls["load"] += 1
        return CountingLinear()
    hub = make_hub(tmp_path, {"logreg": contract,
                             "linear_svm": {"unavailable_reason": "fixture missing weights"}}, {"linear": load})
    def explain(*_, **__):
        calls["explain"] += 1
        return {"status": "ok", "contributions": []}
    hub.linear_explainer = explain
    with TestClient(create_app(hub=hub)) as client:
        yield client, hub, calls


def upload(client, payload, model_id="logreg"):
    return client.post("/predict/batch/csv", files={"file": ("input.csv", payload, "text/csv")}, data={"model_id": model_id})


def test_aliases_and_batch_match_single_with_stable_order(serving):
    client, _, calls = serving
    sentence = "thầy dạy rõ nhưng hơi nhanh"
    single = client.post("/predict", json={"text": sentence}).json()
    alias = client.post("/api/predict", json={"text": sentence}).json()
    assert single["prediction"] == alias["prediction"]
    texts = [sentence, "   ", sentence, "x" * 2001, None, 12, {"text": "bad shape"}]
    for route in ("/predict/batch", "/api/predict/batch"):
        response = client.post(route, json={"texts": texts})
        assert response.status_code == 200
        data = response.json()
        assert (data["success_count"], data["error_count"]) == (2, 5)
        assert [r["row_index"] for r in data["results"]] == list(range(7))
        for index in (0, 2):
            item = data["results"][index]
            assert item["result"]["prediction"] == single["prediction"]
            assert item["result"]["lineage"] == single["lineage"]
            assert item["result"]["explanation"]["status"] == "disabled"
        assert data["results"][1]["error"]["code"] == "empty_text"
        assert data["results"][3]["error"]["code"] == "text_too_long"
    assert calls["load"] == 1
    assert calls["explain"] == 2  # Single calls only.


def test_batch_explanations_are_opt_in(serving):
    client, _, calls = serving
    assert client.post("/predict/batch", json={"texts": ["hay", "hay"], "explain": True}).status_code == 200
    assert calls["explain"] == 2


@pytest.mark.parametrize("texts", [[], ["hay"] * 101])
def test_json_bounds_reject_before_inference(serving, texts):
    client, _, calls = serving
    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422
    assert calls["predict"] == 0


def test_exact_row_and_character_bounds(serving):
    client, _, _ = serving
    response = client.post("/predict/batch", json={"texts": ["x" * 2000] * 100})
    assert response.status_code == 200
    assert response.json()["success_count"] == 100


def test_unavailable_model_fails_whole_request_without_inference(serving):
    client, _, calls = serving
    result = client.post("/predict/batch", json={"texts": ["hay", ""], "model_id": "linear_svm"})
    assert result.status_code == 503
    assert result.json()["detail"]["reason"] == "ValueError: fixture missing weights"
    assert upload(client, b"text\nhay\n", "linear_svm").status_code == 503
    assert calls["predict"] == 0


@pytest.mark.parametrize("newline", ["\r\n", "\n"])
def test_csv_bom_accents_quotes_multiline_duplicates_and_blanks(serving, newline):
    client, _, _ = serving
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator=newline)
    writer.writerow(["ignored", "text"])
    originals = ['thầy nói "rõ", nhưng nhanh', "dòng một\ndòng hai", "hay", "hay", ""]
    for text in originals:
        writer.writerow(["unused", text])
    response = upload(client, ("\ufeff" + buffer.getvalue()).encode("utf-8"))
    assert response.status_code == 200, response.text
    data = response.json()
    assert [r["text"] for r in data["results"]] == originals
    assert [r["row_index"] for r in data["results"]] == list(range(5))
    assert data["success_count"] == 4
    assert data["results"][-1]["error"]["code"] == "empty_text"


@pytest.mark.parametrize("payload", [b"", b"comment\nhay\n", b"text,text\na,b\n", b'text\n"unclosed',
    b'text\n"a"bad\n', b"text\n\xff", b"text\na,b\n", b"text\n"])
def test_bad_csv_rejected_before_inference(serving, payload):
    client, _, calls = serving
    response = upload(client, payload)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "invalid_csv"
    assert calls["predict"] == 0


def test_csv_byte_and_row_limits_before_inference(serving):
    client, _, calls = serving
    for payload in (b"text\n" + b"x" * MAX_CSV_BYTES, b"text\n" + b"hay\n" * 101):
        assert upload(client, payload).status_code == 413
        assert calls["predict"] == 0
    assert upload(client, b"text\n" + b"hay\n" * 100).json()["success_count"] == 100


def test_csv_long_field_is_row_error_and_blank_record_preserved(serving):
    client, _, _ = serving
    response = upload(client, b"text\n" + b"x" * 150000 + b"\n\nhay\n")
    assert response.status_code == 200
    assert [r["status"] for r in response.json()["results"]] == ["error", "error", "ok"]


def test_non_normalized_outer_text_is_retained_but_prediction_matches_single(serving):
    client, _, _ = serving
    original = "  hay  "
    row = client.post("/predict/batch", json={"texts": [original]}).json()["results"][0]
    assert row["text"] == original
    assert row["result"]["text"] == "hay"
    assert row["result"]["prediction"] == client.post("/predict", json={"text": original}).json()["prediction"]


def test_invalid_model_output_is_a_row_error(serving):
    client, hub, _ = serving
    hub.models["logreg"].predict_proba = lambda *_: np.array([[np.nan, .5, .5]])
    response = client.post("/predict/batch", json={"texts": ["hay", "", "hay"]})
    assert response.status_code == 200
    assert response.json()["error_count"] == 3
    assert response.json()["results"][0]["error"]["code"] == "invalid_model_output"


def test_exact_csv_byte_bound(serving):
    client, _, _ = serving
    payload = b"text\n" + b"x" * (MAX_CSV_BYTES - 6) + b"\n"
    assert len(payload) == MAX_CSV_BYTES
    response = upload(client, payload)
    assert response.status_code == 200
    assert response.json()["results"][0]["error"]["code"] == "text_too_long"


@pytest.mark.parametrize("count", [0, 2])
def test_probability_row_cardinality_must_match_input(serving, count):
    client, hub, _ = serving
    hub.models["logreg"].predict_proba = lambda *_: np.tile([.4, .45, .15], (count, 1))
    response = client.post("/predict/batch", json={"texts": ["hay"]})
    assert response.status_code == 200
    assert response.json()["results"][0]["error"]["code"] == "invalid_model_output"
    assert client.post("/predict", json={"text": "hay"}).status_code == 503


def test_csv_inference_runs_off_the_async_event_loop(serving, monkeypatch):
    import asyncio
    client, hub, _ = serving
    original = hub.predict_batch
    calls = []
    def worker(*args, **kwargs):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(hub, "predict_batch", worker)
    assert upload(client, b"text\nhay\n").status_code == 200
    assert calls == [True]

"""End-to-end tests for Student/Admin auth, all-model scoring, model-filtered views, 1/N weighting, 7 aspects, inquiry filter, and admin safety."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import MAX_OCCLUSION_UNITS, _explain_phobert_occlusion, create_app
from tests.test_inference_contract import FakeLinear, contract, make_hub


class KeywordFakeLinear(FakeLinear):
    def predict_proba(self, texts):
        rows = []
        for t in texts:
            low = t.lower()
            if any(w in low for w in ("khó hiểu", "gắt", "buồn ngủ", "chậm")):
                rows.append([0.82, 0.10, 0.08])
            elif any(w in low for w in ("bình thường", "đúng giờ")):
                rows.append([0.10, 0.78, 0.12])
            else:
                rows.append([0.07, 0.11, 0.82])
        return np.asarray(rows, dtype=float)


class OppositeFakeLinear(FakeLinear):
    """Second model that predicts Negative on everything so switching models produces distinct outputs."""

    def predict_proba(self, texts):
        return np.tile([0.85, 0.08, 0.07], (len(texts), 1))


@pytest.fixture
def demo_client(tmp_path, contract):
    hub = make_hub(tmp_path, {"logreg": contract}, {"linear": lambda *_: KeywordFakeLinear()})
    hub.linear_explainer = lambda _m, text, cid, **_: {
        "status": "ok",
        "score_space": "raw_linear_decision",
        "contributions": [
            {"feature": w.strip(".,!?"), "contribution": 0.35}
            for w in text.split()
            if len(w.strip(".,!?")) > 2
        ][:5],
    }
    with TestClient(create_app(hub=hub, demo_db_path=tmp_path / "demo.db")) as client:
        yield client


def test_role_tabs_tagging_7_aspects_delete_and_rename(demo_client):
    client = demo_client
    reg = client.post("/api/auth/register", json={"username": "sv_test", "password": "secret", "display_name": "Tuấn"})
    assert reg.status_code == 200 and reg.json()["user"]["role"] == "student"
    assert client.post("/api/auth/login", json={"username": "sv_test", "password": "secret", "role_tab": "admin"}).status_code == 403

    p_pos = client.post("/api/posts", json={"content": "Thầy #Nguyễn Minh An dạy hay, chấm dễ, tích cực", "model_id": "logreg"})
    assert p_pos.status_code == 200 and p_pos.json()["analyzed"] is True
    post_id = p_pos.json()["post"]["id"]
    lec_id = p_pos.json()["post"]["tagged_lecturers"][0]["id"]
    assert {"teaching_skill", "grading", "behavior"}.issubset({a["aspect_id"] for a in p_pos.json()["aspects"]})

    assert client.post("/api/posts", json={"content": "#Nguyễn Minh An nhiệt tình dễ hiểu nhưng chấm điểm hơi gắt.", "model_id": "logreg"}).status_code == 200
    assert client.post(f"/api/posts/{post_id}/react").json()["reaction_count"] == 1
    assert client.post(f"/api/posts/{post_id}/comments", json={"content": "#Nguyễn Minh An dạy bình thường và đúng giờ.", "model_id": "logreg"}).status_code == 200
    p_neg = client.post("/api/posts", json={"content": "#Nguyễn Minh An giảng khó hiểu và buồn ngủ.", "model_id": "logreg"})
    post_neg_id = p_neg.json()["post"]["id"]

    assert client.delete(f"/api/posts/{post_neg_id}").status_code == 403
    assert client.patch(f"/api/lecturers/{lec_id}", json={"name": "Giảng viên X"}).status_code == 403

    detail = client.get(f"/api/lecturers/{lec_id}", params={"model_id": "logreg"}).json()
    assert detail["model_id"] == "logreg"
    assert detail["summary"]["total_reviews"] == 4 and detail["summary"]["unique_reviewers"] == 1
    assert all(len(detail["word_clouds"][k]) > 0 for k in ("positive", "neutral", "negative"))
    assert len(detail["aspect_chart"]) == 7
    by_asp = {a["aspect_id"]: a for a in detail["aspect_chart"]}
    assert "general" not in by_asp and by_asp["teaching_skill"]["positive"] > 0 and by_asp["grading"]["negative"] > 0

    client.post("/api/auth/logout")
    assert client.post("/api/auth/login", json={"username": "admin", "password": "admin123", "role_tab": "admin"}).status_code == 200
    renamed = client.patch(f"/api/lecturers/{lec_id}", json={"name": "Giảng viên Demo A"})
    assert renamed.status_code == 200 and renamed.json()["updated_posts"] >= 3
    assert client.delete(f"/api/posts/{post_neg_id}").status_code == 200
    assert client.get(f"/api/lecturers/{lec_id}", params={"model_id": "logreg"}).json()["summary"]["total_reviews"] == 3


def test_anti_spam_weighting_and_inquiry_filter(demo_client):
    client = demo_client
    assert client.post("/api/auth/login", json={"username": "sv_demo", "password": "123456", "role_tab": "student"}).status_code == 200

    q = client.post("/api/posts", json={"content": "Cho em xin review về #Nguyễn Minh An với ạ?", "model_id": "logreg"}).json()
    assert q["analyzed"] is False and q["skipped_inquiry"] is True
    lec_an = q["post"]["tagged_lecturers"][0]["id"]
    assert client.get(f"/api/lecturers/{lec_an}").json()["summary"]["total_reviews"] == 0

    client.post("/api/posts", json={"content": "#Nguyễn Minh An khó hiểu nhưng #Trần Thu Hà dạy hay.", "model_id": "logreg"})
    client.post("/api/posts", json={"content": "#Nguyễn Minh An chấm gắt quá.", "model_id": "logreg"})
    client.post("/api/posts", json={"content": "#Nguyễn Minh An buồn ngủ nhưng #Trần Thu Hà nhiệt tình.", "model_id": "logreg"})
    client.post("/api/auth/logout")
    client.post("/api/auth/register", json={"username": "sv_two", "password": "secret"})
    client.post("/api/posts", json={"content": "#Nguyễn Minh An dạy hay, chấm dễ, tích cực.", "model_id": "logreg"})

    summary = client.get(f"/api/lecturers/{lec_an}").json()["summary"]
    assert summary["total_reviews"] == 4 and summary["unique_reviewers"] == 2
    assert summary["percentages"]["positive"] == 50.0 and summary["percentages"]["negative"] == 50.0


def test_all_models_computed_and_filtered_independently(tmp_path, contract):
    spec_svm = {**contract, "display_name": "linear_svm", "model_version": "fixture-svm:v1"}
    loaders_idx = {"n": 0}

    def load_linear(spec, _root):
        return OppositeFakeLinear() if spec["display_name"] == "linear_svm" else KeywordFakeLinear()

    hub = make_hub(tmp_path, {"logreg": contract, "linear_svm": spec_svm}, {"linear": load_linear})
    hub.linear_explainer = lambda _m, text, cid, model_id, **_: {
        "status": "ok",
        "score_space": "raw_linear_decision",
        "contributions": [{"feature": "svm_tok" if "svm" in model_id else "lr_tok", "contribution": 0.4}],
    }

    with TestClient(create_app(hub=hub, demo_db_path=tmp_path / "multi.db")) as client:
        assert client.post("/api/auth/login", json={"username": "admin", "password": "admin123", "role_tab": "admin"}).status_code == 200
        res = client.post("/api/posts", json={"content": "#Nguyễn Minh An dạy hay và nhiệt tình.", "model_id": "logreg"})
        assert res.status_code == 200
        body = res.json()
        assert set(body["analyzed_models"]) == {"logreg", "linear_svm"}
        post_id = body["post"]["id"]
        lec_id = body["post"]["tagged_lecturers"][0]["id"]

        # Directory & detail under logreg -> 1 positive review, only lr_tok
        dir_lr = client.get("/api/lecturers", params={"q": "Minh An", "model_id": "logreg"}).json()["items"][0]
        assert dir_lr["review_count"] == 1 and dir_lr["sentiment_pct"]["positive"] == 100.0
        det_lr = client.get(f"/api/lecturers/{lec_id}", params={"model_id": "logreg"}).json()
        assert det_lr["summary"]["total_reviews"] == 1
        assert det_lr["summary"]["percentages"]["positive"] == 100.0
        assert {w["token"] for w in det_lr["word_clouds"]["positive"]} == {"lr tok"}

        # Switching to linear_svm -> 1 negative review, only svm_tok (no mixing!)
        dir_svm = client.get("/api/lecturers", params={"q": "Minh An", "model_id": "linear_svm"}).json()["items"][0]
        assert dir_svm["review_count"] == 1 and dir_svm["sentiment_pct"]["negative"] == 100.0
        det_svm = client.get(f"/api/lecturers/{lec_id}", params={"model_id": "linear_svm"}).json()
        assert det_svm["summary"]["total_reviews"] == 1
        assert det_svm["summary"]["percentages"]["negative"] == 100.0
        assert {w["token"] for w in det_svm["word_clouds"]["negative"]} == {"svm tok"}

        # Deleting the post cascades cleanly across BOTH models
        assert client.delete(f"/api/posts/{post_id}").status_code == 200
        assert client.get(f"/api/lecturers/{lec_id}", params={"model_id": "logreg"}).json()["summary"]["total_reviews"] == 0
        assert client.get(f"/api/lecturers/{lec_id}", params={"model_id": "linear_svm"}).json()["summary"]["total_reviews"] == 0


def test_phobert_occlusion_caps_long_inputs():
    class Dummy:
        def predict(self, texts):
            return [{"probabilities": {"negative": 0.1, "neutral": 0.1, "positive": 0.8}} for _ in texts]

    assert MAX_OCCLUSION_UNITS == 24
    occ = _explain_phobert_occlusion(Dummy(), " ".join(f"tu{i}" for i in range(40)), 2, 5)
    assert occ["truncated_for_occlusion"] is True and "24" in occ["note"]

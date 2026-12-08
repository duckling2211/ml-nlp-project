import numpy as np
import pytest

from src.explain.attributor import explain_linear
from src.models.linear_baselines import fit_candidate
from tests.test_linear_baselines import identity_segmenter, linear_frames


@pytest.fixture(params=["logreg", "linear_svm"])
def explained_model(request, linear_frames):
    train, dev = linear_frames
    model, _ = fit_candidate(train, dev, {"family": request.param, "C": 1., "policy": "keep", "discourse": True},
                             segmenter=identity_segmenter)
    return request.param, model


@pytest.mark.parametrize("text", ["không tốt", "neverinvocabulary", ""])
@pytest.mark.parametrize("top_k", [0, 2, None])
def test_scores_reconstruct_with_residual_and_oov(explained_model, text, top_k):
    name, model = explained_model
    for class_id in (0, 1, 2):
        result = explain_linear(model, text, class_id, model_id="fixture:" + name, top_k=top_k)
        assert result["status"] == "ok"
        reconstruction = result["bias"] + result["omitted_contribution"] + sum(c["contribution"] for c in result["contributions"])
        assert reconstruction == pytest.approx(result["score"], abs=1e-8)
        if name == "linear_svm":
            assert result["score_space"] == "mean_raw_svm_margin"
            assert result["score"] == pytest.approx(np.mean([f["score"] for f in result["folds"]]))
            for fold in result["folds"]:
                assert fold["bias"] + fold["omitted_contribution"] + sum(c["contribution"] for c in fold["contributions"]) == pytest.approx(fold["score"])


def test_discourse_features_use_actual_linear_column_weights(linear_frames):
    train, dev = linear_frames
    model, _ = fit_candidate(train, dev, {"family": "logreg", "C": 1., "policy": "keep", "discourse": True}, segmenter=identity_segmenter)
    result = explain_linear(model, "không tốt", 0, model_id="fixture:lr", top_k=None)
    names = model.named_steps["features"].get_feature_names_out().tolist()
    item = next(c for c in result["contributions"] if c["feature"] == "discourse::has_negation")
    index = names.index(item["feature"])
    assert item["value"] == 1
    assert item["contribution"] == model.named_steps["classifier"].coef_[0, index]


def test_unsupported_phobert_is_explicit():
    result = explain_linear(object(), "hay", 2, model_id="phobert:fixture")
    assert result["status"] == "unsupported" and "contributions" not in result


def test_invalid_class_or_top_k_is_rejected():
    with pytest.raises(ValueError):
        explain_linear(object(), "hay", 5, model_id="fixture")
    with pytest.raises(ValueError):
        explain_linear(object(), "hay", 2, model_id="fixture", top_k=-1)

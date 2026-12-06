"""Additive linear-score explanations, including fold margins for calibrated SVM."""

from collections import defaultdict

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline


def _display(components, bias, score, top_k):
    ordered = sorted(components, key=lambda item: (-abs(item["contribution"]), item["feature"]))
    shown = ordered if top_k is None else ordered[:top_k]
    omitted = ordered[len(shown):]
    return {"contributions": shown, "omitted_contribution": float(sum(item["contribution"] for item in omitted)),
            "bias": float(bias), "score": float(score), "total_active_features": len(ordered)}


def _pipeline_contributions(pipeline, text, class_id, top_k):
    if set(pipeline.named_steps) != {"features", "classifier"}:
        raise ValueError("Unsupported linear pipeline layout")
    transform, classifier = pipeline.named_steps["features"], pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    if classes != [0, 1, 2]:
        raise ValueError("Linear explanations require class order [0,1,2]")
    index = classes.index(class_id)
    vector = transform.transform([text]).getrow(0)
    names = transform.get_feature_names_out()
    weights = classifier.coef_[index]
    bias = classifier.intercept_[index]
    score = classifier.decision_function(vector)[0, index]
    components = [{"feature": str(names[j]), "contribution": float(value * weights[j]),
                   "value": float(value), "weight": float(weights[j])}
                  for j, value in zip(vector.indices, vector.data) if value != 0]
    reconstructed = bias + sum(item["contribution"] for item in components)
    if not np.isclose(reconstructed, score, rtol=1e-8, atol=1e-8):
        raise ValueError("Feature contributions do not reconstruct the raw class score")
    return _display(components, bias, score, top_k), components


def explain_linear(model, text, class_id, *, model_id, top_k=10):
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("A persisted model/version ID is required")
    if class_id not in (0, 1, 2) or isinstance(class_id, bool):
        raise ValueError("class_id must be 0,1 or 2")
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ValueError("top_k must be a nonnegative integer or None")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    base = {"model_id": model_id, "class_id": class_id, "tolerance": 1e-8}
    if isinstance(model, Pipeline):
        result, _ = _pipeline_contributions(model, text, class_id, top_k)
        return {**base, "status": "ok", "score_space": "raw_linear_decision", **result}
    if isinstance(model, CalibratedClassifierCV):
        folds, aggregate = [], defaultdict(float)
        for index, calibrated in enumerate(model.calibrated_classifiers_):
            result, components = _pipeline_contributions(calibrated.estimator, text, class_id, top_k)
            folds.append({"fold": index, **result})
            for item in components:
                aggregate[item["feature"]] += item["contribution"]
        count = len(folds)
        if not count:
            raise ValueError("No fitted calibration folds")
        components = [{"feature": name, "contribution": value / count} for name, value in aggregate.items()]
        bias, score = np.mean([f["bias"] for f in folds]), np.mean([f["score"] for f in folds])
        return {**base, "status": "ok", "score_space": "mean_raw_svm_margin",
                "note": "Fold margins are additive; these contributions do not explain calibrated probabilities.",
                "folds": folds, **_display(components, bias, score, top_k)}
    return {**base, "status": "unsupported", "reason": "No validated linear feature decomposition for this model"}

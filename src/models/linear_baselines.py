"""Train-only linear models, calibrated SVM, fixed-label metrics and artifact I/O."""

from itertools import product
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features.normalizer import canonical_text
from src.features.tfidf_vectorizer import VietnameseTfidf

LABELS = np.array([0, 1, 2])
POLICY_ORDER = ("keep", "normalize", "drop")


def validate_frame(frame, split):
    required = {"split", "idx", "sent", "sentiment", "topic"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"Missing or empty {split} frame")
    if not frame["split"].eq(split).all() or not frame["topic"].eq(0).all():
        raise ValueError(f"Expected only topic-0 {split} rows")
    if not frame.sent.map(lambda s: isinstance(s, str)).all() or frame.idx.duplicated().any():
        raise ValueError("Invalid sentences or duplicate row identities")
    if not frame.sentiment.isin(LABELS).all() or not np.issubdtype(frame.sentiment.dtype, np.integer):
        raise ValueError("Labels must be integers in [0,1,2]")
    if not np.issubdtype(frame.idx.dtype, np.integer) or (frame.idx < 0).any():
        raise ValueError("idx must be original nonnegative integers")


def summarize(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1.mean()),
            "per_class": {str(c): {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                          for c, p, r, f, n in zip(LABELS, precision, recall, f1, support)}}


def calibration_folds(texts, y, *, n_splits=3, seed=42):
    y = np.asarray(y)
    groups = np.array([canonical_text(s) for s in texts])
    if set(np.unique(y)) != {0, 1, 2} or any(len(set(groups[y == c])) < n_splits for c in LABELS):
        raise ValueError("Insufficient independent train groups per class for calibration")
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(groups, y, groups))
    for train, calibration in folds:
        if set(y[train]) != {0, 1, 2} or set(y[calibration]) != {0, 1, 2}:
            raise ValueError("Calibration fold lacks a class; change train sampling, never use dev labels")
        if set(groups[train]) & set(groups[calibration]):
            raise ValueError("Duplicate text crossed calibration folds")
    return folds


def build_model(params, texts, y, *, tfidf_config=None, feature_config=None, segmenter=None, seed=42):
    features = VietnameseTfidf(params["policy"], params["discourse"], tfidf_config, feature_config, segmenter)
    if params["family"] == "logreg":
        # sklearn >=1.8 moved the L2 setting from penalty to l1_ratio.
        modern = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)
        l2 = {"l1_ratio": 0.0} if modern else {"penalty": "l2"}
        estimator = LogisticRegression(C=params["C"], class_weight=params.get("class_weight"),
                                       solver="lbfgs", max_iter=params.get("max_iter", 1000),
                                       random_state=seed, **l2)
        return Pipeline([("features", features), ("classifier", estimator)])
    if params["family"] != "linear_svm":
        raise ValueError("Unknown model family")
    estimator = LinearSVC(C=params["C"], class_weight="balanced", random_state=seed,
                          max_iter=params.get("max_iter", 1000), dual="auto")
    pipeline = Pipeline([("features", features), ("classifier", estimator)])
    return CalibratedClassifierCV(pipeline, method="sigmoid", ensemble=True,
                                  cv=calibration_folds(texts, y, seed=seed), n_jobs=1)


def ordered_probabilities(model, texts):
    if set(model.classes_) != {0, 1, 2}:
        raise ValueError("A fitted model is missing a required class")
    probs = model.predict_proba(texts)[:, [list(model.classes_).index(c) for c in LABELS]]
    validate_probabilities(probs, len(texts))
    return probs


def validate_probabilities(probs, n):
    if probs.shape != (n, 3) or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Invalid class-ordered probability array")
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-8):
        raise ValueError("Probability rows must sum to one")


def fit_candidate(train, dev, params, **kwargs):
    validate_frame(train, "train")
    validate_frame(dev, "dev")
    start = time.perf_counter()
    texts, y = train.sent.tolist(), train.sentiment.to_numpy()
    model = build_model(params, texts, y, **kwargs)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(texts, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in seen)
    train_probs = ordered_probabilities(model, texts)
    dev_probs = ordered_probabilities(model, dev.sent.tolist())
    record = {"params": dict(params), "converged": converged, "status": "ok" if converged else "non_converged",
              "warnings": [str(w.message) for w in seen], "train_count": len(train), "dev_count": len(dev),
              "train": summarize(y, train_probs.argmax(axis=1)),
              "dev": summarize(dev.sentiment.to_numpy(), dev_probs.argmax(axis=1)),
              "elapsed_seconds": time.perf_counter() - start}
    return model, record


def candidate_grid(config):
    for policy, discourse in product(POLICY_ORDER, (False, True)):
        for c, weight in product(config["logistic_regression"]["C_grid"], config["logistic_regression"]["class_weight_grid"]):
            yield {"family": "logreg", "policy": policy, "discourse": discourse, "C": float(c),
                   "class_weight": weight, "max_iter": config["logistic_regression"]["max_iter"]}
        for c in config["linear_svm"]["C_grid"]:
            yield {"family": "linear_svm", "policy": policy, "discourse": discourse, "C": float(c),
                   "class_weight": "balanced", "max_iter": config["linear_svm"].get("max_iter", 1000)}


def selection_key(record):
    p = record["params"]
    return (-record["dev"]["macro_f1"], p["C"], p.get("class_weight") is not None,
            POLICY_ORDER.index(p["policy"]), p["discourse"])


def export_models(models, dev, metadata, model_dir, prediction_path):
    validate_frame(dev, "dev")
    model_dir, prediction_path = Path(model_dir), Path(prediction_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"y_true": dev.sentiment.to_numpy(dtype=int), "idx": dev.idx.to_numpy(dtype=int)}
    for family, model in models.items():
        target = model_dir / f"{family}.joblib"
        joblib.dump(model, target)
        arrays[f"probs_{family}"] = ordered_probabilities(model, dev.sent.tolist())
        np.testing.assert_allclose(arrays[f"probs_{family}"], ordered_probabilities(joblib.load(target), dev.sent.tolist()), atol=1e-12)
    np.savez_compressed(prediction_path, **arrays)
    payload = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    prediction_path.with_suffix(".meta.json").write_text(payload, encoding="utf-8")
    (model_dir / "metadata.json").write_text(payload, encoding="utf-8")
    return arrays

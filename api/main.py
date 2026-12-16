"""FastAPI inference, XAI, and selective-prediction service for UIT-VSFC Lecturer Sentiment."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.explain.attributor import explain_linear

ROOT_DIR = Path(__file__).resolve().parents[1]
REGISTRY_V11 = ROOT_DIR / "models" / "registry" / "v1.1.0"
REGISTRY_V10 = ROOT_DIR / "models" / "registry" / "v1.0.0"
REGISTRY_DIR = REGISTRY_V11 if REGISTRY_V11.is_dir() else REGISTRY_V10
LINEAR_DIR = ROOT_DIR / "artifacts" / "checkpoints" / "linear"
CALIB_PATH = ROOT_DIR / "artifacts" / "eval" / "calibration_report.json"
WEB_INDEX = ROOT_DIR / "web" / "index.html"

LABEL_VI = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}
LABEL_EN = {0: "negative", 1: "neutral", 2: "positive"}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Vietnamese student feedback text")
    model_id: Literal["phobert_ens_ls_v2", "phobert_weighted", "logreg", "linear_svm"] = Field(
        default="logreg",
        description="Model identifier to run inference with",
    )
    top_k: int = Field(default=8, ge=1, le=25, description="Number of top feature attributions to return")
    abstain_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional normalized Shannon entropy threshold [0, 1]; above this value flags needs_human_review=True",
    )


def _apply_neutral_threshold(probs: np.ndarray, tau_neutral: float) -> int:
    if float(probs[1]) >= float(tau_neutral):
        return 1
    return int(np.argmax(probs))


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-12, 1.0)) / float(temperature)
    log_p -= np.max(log_p)
    exp_p = np.exp(log_p)
    return exp_p / np.sum(exp_p)


def _normalized_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(3.0))


def _explain_phobert_occlusion(predictor: Any, text: str, target_class: int, top_k: int) -> dict[str, Any]:
    words = text.split()
    if len(words) <= 1:
        return {
            "status": "ok",
            "method": "leave_one_token_out_occlusion",
            "score_space": "target_class_probability_delta",
            "note": "Single-token input; occlusion delta is not applicable.",
            "contributions": [],
        }
    base_res = predictor.predict([text])[0]
    cls_key = LABEL_EN[target_class]
    base_p = float(base_res["probabilities"][cls_key])
    variants = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    var_res = predictor.predict(variants)
    deltas = []
    for idx_tok, (tok, res) in enumerate(zip(words, var_res)):
        delta = base_p - float(res["probabilities"][cls_key])
        deltas.append({"feature": f"{tok} [pos={idx_tok}]", "contribution": round(delta, 6)})
    deltas.sort(key=lambda item: (-abs(item["contribution"]), item["feature"]))
    return {
        "status": "ok",
        "method": "leave_one_token_out_occlusion",
        "score_space": "target_class_probability_delta",
        "note": "Measures P(y=c | x) - P(y=c | x without token i). Non-additive contextual attribution.",
        "contributions": deltas[:top_k],
    }


class ModelHub:
    """Loads persisted registry metadata and available local checkpoints without mocking."""

    def __init__(self) -> None:
        self.manifest = json.loads((REGISTRY_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads((REGISTRY_DIR / "thresholds.json").read_text(encoding="utf-8"))
        self.calib = json.loads(CALIB_PATH.read_text(encoding="utf-8")) if CALIB_PATH.is_file() else {}

        self.models: dict[str, Any] = {}
        self.model_info: dict[str, dict[str, Any]] = {}

        # Register PhoBERT checkpoints if present locally
        phobert_specs = [
            ("phobert_ens_ls_v2", "PhoBERT-base-v2 (ENS + Label Smoothing v2)", ROOT_DIR / "artifacts" / "checkpoints" / "phobert_ens_ls_v2", 0.50, 0.85, 0.96),
            ("phobert_weighted", "PhoBERT-base-v2 (Weighted CE v1)", ROOT_DIR / self.manifest["checkpoint_path"], float(self.thresholds.get("tau_neutral", 0.51)), 0.8181, 0.9546),
        ]
        for mid, disp, ckpt_dir, default_tau, ref_f1, ref_acc in phobert_specs:
            has_weights = ckpt_dir.is_dir() and any(ckpt_dir.glob(pat) for pat in ("*.safetensors", "pytorch_model*.bin"))
            v2_summary_file = ckpt_dir / "v2_dev_summary.json"
            temp_T = 1.0
            if v2_summary_file.is_file():
                v2_meta = json.loads(v2_summary_file.read_text(encoding="utf-8"))
                default_tau = float(v2_meta.get("tau_neutral_dev", default_tau))
                temp_T = float(v2_meta.get("temperature_T_dev", 1.0))

            if has_weights:
                from src.models.registry import SentimentPredictor
                try:
                    predictor = SentimentPredictor(registry_dir=REGISTRY_DIR, ckpt_dir=ckpt_dir, local_files_only=True)
                except Exception:
                    predictor = SentimentPredictor(registry_dir=REGISTRY_DIR, ckpt_dir=ckpt_dir, local_files_only=False)
                self.models[mid] = predictor
                self.model_info[mid] = {
                    "model_id": mid,
                    "display_name": disp,
                    "family": "transformer",
                    "available": True,
                    "tau_neutral": default_tau,
                    "temperature_T": temp_T,
                    "xai_method": "leave_one_token_out_occlusion",
                    "locked_test_macro_f1": ref_f1,
                    "locked_test_accuracy": ref_acc,
                }
            elif mid == "phobert_weighted":
                self.model_info[mid] = {
                    "model_id": mid,
                    "display_name": disp,
                    "family": "transformer",
                    "available": False,
                    "tau_neutral": default_tau,
                    "temperature_T": temp_T,
                    "xai_method": "leave_one_token_out_occlusion",
                    "locked_test_macro_f1": ref_f1,
                    "locked_test_accuracy": ref_acc,
                    "unavailable_reason": (
                        f"Local weights missing at {ckpt_dir.relative_to(ROOT_DIR).as_posix()}. "
                        f"Sync from Google Drive to enable live PhoBERT inference."
                    ),
                }

        # Linear models
        logreg_path = LINEAR_DIR / "logreg.joblib"
        if logreg_path.is_file():
            self.models["logreg"] = joblib.load(logreg_path)
            self.model_info["logreg"] = {
                "model_id": "logreg",
                "display_name": "TF-IDF + Logistic Regression (Balanced, C=10)",
                "family": "linear",
                "available": True,
                "tau_neutral": 0.64,
                "temperature_T": float(self.calib.get("logreg", {}).get("temperature_T", 1.0)),
                "xai_method": "exact_additive_log_odds",
                "locked_test_macro_f1": 0.7285,
                "locked_test_accuracy": 0.9127,
            }

        svm_path = LINEAR_DIR / "linear_svm.joblib"
        if svm_path.is_file():
            self.models["linear_svm"] = joblib.load(svm_path)
            self.model_info["linear_svm"] = {
                "model_id": "linear_svm",
                "display_name": "TF-IDF + Calibrated Linear SVM (C=1.0)",
                "family": "linear",
                "available": True,
                "tau_neutral": 0.17,
                "temperature_T": float(self.calib.get("linear_svm", {}).get("temperature_T", 1.0)),
                "xai_method": "fold_mean_additive_margin",
                "locked_test_macro_f1": 0.7099,
                "locked_test_accuracy": 0.9114,
            }

    def predict_one(self, text: str, model_id: str, top_k: int, abstain_threshold: float | None = None) -> dict[str, Any]:
        if model_id not in self.model_info:
            raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
        info = self.model_info[model_id]
        if not info["available"]:
            raise HTTPException(status_code=503, detail=info["unavailable_reason"])

        t0 = time.perf_counter()
        if model_id.startswith("phobert"):
            predictor = self.models[model_id]
            raw = predictor.predict([text])[0]
            probs = np.array(
                [raw["probabilities"]["negative"], raw["probabilities"]["neutral"], raw["probabilities"]["positive"]],
                dtype=float,
            )
            pred_id = _apply_neutral_threshold(probs, float(info["tau_neutral"]))
            explanation = _explain_phobert_occlusion(predictor, text, pred_id, top_k)
        else:
            estimator = self.models[model_id]
            probs = np.asarray(estimator.predict_proba([text])[0], dtype=float)
            pred_id = _apply_neutral_threshold(probs, float(info["tau_neutral"]))
            persisted_id = f"linear-20261206T045701591525Z:{model_id}"
            explanation = explain_linear(estimator, text, pred_id, model_id=persisted_id, top_k=top_k)

        probs_cal = _apply_temperature(probs, float(info["temperature_T"]))
        entropy = _normalized_entropy(probs_cal)
        needs_review = bool(abstain_threshold is not None and entropy > abstain_threshold)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "text": text,
            "model_id": model_id,
            "model_name": info["display_name"],
            "tau_neutral": info["tau_neutral"],
            "temperature_T": info["temperature_T"],
            "prediction": {
                "label_id": pred_id,
                "label_en": LABEL_EN[pred_id],
                "label_vi": LABEL_VI[pred_id],
                "confidence": round(float(probs_cal[pred_id]), 6),
                "normalized_entropy": round(entropy, 6),
                "needs_human_review": needs_review,
                "probabilities": {
                    "negative": round(float(probs_cal[0]), 6),
                    "neutral": round(float(probs_cal[1]), 6),
                    "positive": round(float(probs_cal[2]), 6),
                },
            },
            "explanation": explanation,
            "latency_ms": latency_ms,
        }


hub = ModelHub()
app = FastAPI(
    title="UIT-VSFC Lecturer Sentiment API",
    version=hub.manifest.get("version", "1.0.0"),
    description="Authentic multi-model sentiment classification, calibrated uncertainty, and XAI attribution.",
)


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    if not WEB_INDEX.is_file():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return HTMLResponse(content=WEB_INDEX.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "registry_version": hub.manifest.get("version"),
        "available_models": [m for m, info in hub.model_info.items() if info["available"]],
        "unavailable_models": [m for m, info in hub.model_info.items() if not info["available"]],
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    for cand in ("phobert_ens_ls_v2", "phobert_weighted", "logreg"):
        if cand in hub.model_info and hub.model_info[cand]["available"]:
            default_model = cand
            break
    else:
        default_model = "logreg"
    return {
        "default_model": default_model,
        "registry_manifest": hub.manifest,
        "models": list(hub.model_info.values()),
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    return hub.predict_one(
        text=req.text.strip(),
        model_id=req.model_id,
        top_k=req.top_k,
        abstain_threshold=req.abstain_threshold,
    )

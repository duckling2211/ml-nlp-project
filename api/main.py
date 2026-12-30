"""FastAPI inference, XAI, and selective-prediction service for UIT-VSFC Lecturer Sentiment."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from api.schemas import MAX_BATCH_ROWS, MAX_TEXT_LENGTH, PredictRequest, MetricsResponse
from api.metrics_evidence import recorded_metrics
from api.router_inference import router as inference_router
from api.router_demo import router as demo_router
from api.demo_db import DEFAULT_DEMO_DB_PATH, DemoStore

from src.explain.attributor import explain_linear
from src.models.inference_contract import (neutral_predictions, temperature_probabilities,
    validate_probabilities, validate_model_contract, validate_checkpoint, sha256)

ROOT_DIR = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT_DIR / "configs" / "inference.json"
WEB_INDEX = ROOT_DIR / "web" / "index.html"
WEB_DEMO = ROOT_DIR / "web" / "demo.html"

LABEL_VI = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}
LABEL_EN = {0: "negative", 1: "neutral", 2: "positive"}
MAX_OCCLUSION_UNITS = 24

_ANALYZER_BACK_BAR = (
    '<div style="background:#fff;border-bottom:1px solid #dde3ec;padding:10px 20px;'
    'display:flex;align-items:center;justify-content:space-between;font-family:\"Segoe UI\",system-ui,sans-serif;">'
    '<a href="/" style="display:inline-flex;align-items:center;gap:6px;text-decoration:none;'
    'background:#eff6ff;color:#1d4ed8;border:1px solid #bfdbfe;padding:6px 14px;border-radius:8px;'
    'font-weight:600;font-size:0.9rem;">&larr; Quay lại Diễn đàn Demo</a>'
    '<span style="color:#5a677d;font-size:0.85rem;">Công cụ phân tích đơn lẻ &amp; hàng loạt CSV</span>'
    '</div>'
)


def _apply_neutral_threshold(probs: np.ndarray, tau_neutral: float) -> int:
    return int(neutral_predictions(np.asarray(probs)[None, :], tau_neutral)[0])


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    return temperature_probabilities(np.asarray(probs)[None, :], temperature)[0]


def _normalized_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(3.0))


def _segment_vi_units(text: str) -> list[str]:
    """Segment Vietnamese compound words via pyvi and strip punctuation tokens."""
    import re
    try:
        from pyvi import ViTokenizer
        seg = ViTokenizer.tokenize(text)
        raw_units = [u.replace("_", " ") for u in seg.split()]
    except Exception:
        raw_units = text.split()
    cleaned = []
    for u in raw_units:
        tok = re.sub(r"^[\W_]+|[\W_]+$", "", u, flags=re.UNICODE).strip()
        if tok:
            cleaned.append(tok)
    return cleaned


def _explain_phobert_occlusion(predictor: Any, text: str, target_class: int, top_k: int) -> dict[str, Any]:
    """1..2 pyvi-unit phrase occlusion (each pyvi unit is already a Vietnamese compound word)."""
    all_units = _segment_vi_units(text)
    truncated = len(all_units) > MAX_OCCLUSION_UNITS
    units = all_units[:MAX_OCCLUSION_UNITS]
    if len(units) <= 1:
        return {
            "status": "ok",
            "method": "ngram_phrase_occlusion_1_to_2",
            "score_space": "target_class_probability_delta",
            "note": "Single-unit input; occlusion delta is not applicable.",
            "truncated_for_occlusion": False,
            "contributions": [],
        }

    eval_text = " ".join(units) if truncated else text
    base_res = predictor.predict([eval_text])[0]
    cls_key = LABEL_EN[target_class]
    base_p = float(base_res["probabilities"][cls_key])

    spans: list[tuple[int, int, str]] = []
    variants: list[str] = []
    # 1..2 pyvi units = 1..4 Vietnamese syllables (avoids non-repeating 5..6 syllable fragments)
    max_n = min(2, len(units))
    for n in range(1, max_n + 1):
        for i in range(len(units) - n + 1):
            if n == len(units):
                continue
            phrase = " ".join(units[i : i + n])
            spans.append((i, n, phrase))
            variants.append(" ".join(units[:i] + units[i + n :]))

    if not variants:
        return {
            "status": "ok",
            "method": "ngram_phrase_occlusion_1_to_2",
            "score_space": "target_class_probability_delta",
            "note": "No valid occlusion spans.",
            "truncated_for_occlusion": truncated,
            "contributions": [],
        }

    var_res = predictor.predict(variants)
    deltas = []
    for (idx_tok, n_gram, phrase), res in zip(spans, var_res):
        delta = base_p - float(res["probabilities"][cls_key])
        # Mildly favor concise 1-unit compound words so reusable tokens rank cleanly unless a 2-unit phrase adds clear signal
        rank_weight = 1.0 if n_gram == 1 else 0.78
        deltas.append({
            "feature": f"{phrase} [pos={idx_tok}]",
            "contribution": round(delta, 6),
            "_rank_score": abs(delta) * rank_weight,
        })
    deltas.sort(key=lambda item: (-item["_rank_score"], item["feature"]))
    for d in deltas:
        d.pop("_rank_score", None)

    note = "Exploratory occlusion: P(y=c | x) - P(y=c | x without 1..2-unit phrase). Non-additive contextual attribution."
    if truncated:
        note += f" Evaluated on first {MAX_OCCLUSION_UNITS} segmented units to match PhoBERT's 48-subword window."
    return {
        "status": "ok",
        "method": "ngram_phrase_occlusion_1_to_2",
        "score_space": "target_class_probability_delta",
        "note": note,
        "truncated_for_occlusion": truncated,
        "contributions": deltas[:top_k],
    }


def _load_transformer(spec, root):
    from src.models.registry import SentimentPredictor
    return SentimentPredictor(registry_dir=root / spec["registry_dir"],
                              ckpt_dir=root / spec["checkpoint_path"],
                              local_files_only=True, feature_config=spec["feature_config"])


def _load_linear(spec, root):
    return joblib.load(root / spec["artifact_path"])


class ModelHub:
    """Validate pinned contracts, then load each local model independently."""

    def __init__(self, *, config_path=CONTRACT_PATH, root=ROOT_DIR,
                 loaders=None, linear_explainer=explain_linear):
        self.root = Path(root)
        self.models = {}
        self.model_info = {}
        self.linear_explainer = linear_explainer
        self.manifest = {"version": None}
        self.initialization_error = None
        try:
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
            if config.get("schema_version") != 1 or not isinstance(config.get("models"), dict):
                raise ValueError("Expected schema-version-1 inference contracts")
        except (OSError, ValueError, TypeError) as exc:
            self.initialization_error = str(exc)
            for mid in ("logreg", "linear_svm", "phobert_weighted", "phobert_ens_ls_v2"):
                self.model_info[mid] = {"model_id": mid, "display_name": mid, "available": False,
                                        "unavailable_reason": f"Inference contracts unavailable: {exc}"}
            return
        self.manifest = {"version": config.get("registry_version")}
        loaders = loaders or {"linear": _load_linear, "transformer": _load_transformer}
        for mid, spec in config["models"].items():
            if not isinstance(spec, dict):
                self.model_info[mid] = {"model_id": mid, "display_name": mid, "available": False,
                                        "unavailable_reason": "Invalid model contract: expected an object"}
                continue
            info = {**spec, "model_id": mid, "available": False}
            self.model_info[mid] = info
            try:
                if spec.get("unavailable_reason"):
                    raise ValueError(spec["unavailable_reason"])
                validate_model_contract(spec, self.root)
                self._check_resources(spec)
                model = loaders[spec["family"]](spec, self.root)
                if spec["family"] == "linear" and list(model.classes_) != spec["class_order"]:
                    raise ValueError("Loaded estimator class order differs from frozen contract")
                self.models[mid] = model
                info["available"] = True
            except Exception as exc:
                info["unavailable_reason"] = f"{type(exc).__name__}: {exc}"

    def _check_resources(self, spec):
        if spec["family"] == "linear":
            path = self.root / spec["artifact_path"]
            if not path.is_file() or sha256(path) != spec["artifact_sha256"]:
                raise ValueError(f"Missing or changed local estimator: {path}")
        elif spec["family"] == "transformer":
            ckpt = self.root / spec["checkpoint_path"]
            weights = validate_checkpoint(ckpt)
            declared = spec.get("weight_sha256")
            if declared is not None:
                if set(declared) != {p.name for p in weights} or any(sha256(p) != declared[p.name] for p in weights):
                    raise ValueError("Checkpoint shard identities differ from frozen contract")
            elif len(weights) != 1 or sha256(weights[0]) != spec.get("artifact_sha256"):
                raise ValueError("Checkpoint weights differ from frozen contract")
            registry = self.root / spec["registry_dir"]
            for name in ("manifest.json", "thresholds.json", "tokenizer_config.json"):
                if not (registry / name).is_file():
                    raise ValueError(f"Missing local registry resource: {name}")
            tokenizer = json.loads((registry / "tokenizer_config.json").read_text(encoding="utf-8"))
            if not tokenizer.get("tokenizer_revision") or not spec.get("feature_config"):
                raise ValueError("Missing frozen tokenizer or normalization metadata")
        else:
            raise ValueError("Unsupported model family")

    def require_available(self, model_id):
        if model_id not in self.model_info:
            raise HTTPException(status_code=404, detail={"code": "unknown_model", "model_id": model_id})
        info = self.model_info[model_id]
        if not info["available"]:
            raise HTTPException(status_code=503, detail={"code": "model_unavailable", "model_id": model_id,
                                                        "reason": info["unavailable_reason"]})
        return info

    def predict_one(self, text, model_id, top_k=8, abstain_threshold=None, *, explain=True):
        info = self.require_available(model_id)
        t0 = time.perf_counter()
        model = self.models[model_id]
        try:
            if info["family"] == "transformer":
                matrix = validate_probabilities(model.predict_probabilities([text]))
            else:
                matrix = validate_probabilities(model.predict_proba([text]))
            if matrix.shape != (1, 3):
                raise ValueError("Expected exactly one probability row per input text")
            probs = matrix[0]
            pred_id = _apply_neutral_threshold(probs, info["tau_neutral"])
            calibration = info.get("calibration")
            temperature = calibration["temperature"] if calibration else 1.0
            probs_cal = _apply_temperature(probs, temperature) if calibration else probs.copy()
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=503, detail={"code": "invalid_model_output", "model_id": model_id,
                                                        "reason": str(exc)}) from exc
        if not explain:
            explanation = {"status": "disabled", "contributions": []}
        elif info["family"] == "transformer":
            explanation = _explain_phobert_occlusion(model, text, pred_id, top_k)
        else:
            explanation = self.linear_explainer(model, text, pred_id, model_id=info["model_version"], top_k=top_k)
        entropy = _normalized_entropy(probs_cal)
        as_dict = lambda values: {name: float(p) for name, p in zip(("negative", "neutral", "positive"), values)}
        return {
            "text": text, "model_id": model_id, "model_name": info["display_name"],
            "tau_neutral": info["tau_neutral"], "temperature_T": temperature,
            "lineage": {key: info.get(key) for key in ("model_version", "training_snapshot_id", "adjudication_sha256", "class_order", "decision_probability_space")},
            "calibration_version": calibration["version"] if calibration else None,
            "prediction": {
                "label_id": pred_id, "label_en": LABEL_EN[pred_id], "label_vi": LABEL_VI[pred_id],
                "confidence": float(probs_cal[pred_id]),
                "confidence_space": "temperature_calibrated_uncertainty" if calibration else "original_model_probabilities",
                "normalized_entropy": entropy,
                "needs_human_review": bool(abstain_threshold is not None and entropy > abstain_threshold),
                "decision_probabilities": as_dict(probs),
                "uncertainty_probabilities": as_dict(probs_cal),
                "probabilities": as_dict(probs_cal),
            },
            "explanation": explanation,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    def predict_batch(self, texts, model_id, *, explain=False, top_k=8, abstain_threshold=None):
        self.require_available(model_id)
        if not 1 <= len(texts) <= MAX_BATCH_ROWS:
            raise HTTPException(422, detail={"code": "invalid_batch_size", "reason": "Batch requires 1–100 items"})
        rows = []
        for index, original in enumerate(texts):
            row = {"row_index": index, "text": original if isinstance(original, str) else None,
                   "status": "error", "result": None, "error": None}
            if not isinstance(original, str):
                row["error"] = {"code": "invalid_text_type", "reason": "Text must be a string"}
            elif not original.strip():
                row["error"] = {"code": "empty_text", "reason": "Text must not be blank"}
            elif len(original) > MAX_TEXT_LENGTH:
                row["error"] = {"code": "text_too_long", "reason": "Text limit is 2,000 characters"}
            else:
                try:
                    row["result"] = self.predict_one(original.strip(), model_id, top_k, abstain_threshold, explain=explain)
                    row["status"] = "ok"
                except HTTPException as exc:
                    if exc.status_code != 503 or not isinstance(exc.detail, dict) or exc.detail.get("code") != "invalid_model_output":
                        raise
                    row["error"] = {"code": exc.detail["code"], "reason": exc.detail["reason"]}
            rows.append(row)
        successes = sum(row["status"] == "ok" for row in rows)
        return {"model_id": model_id, "row_count": len(rows), "success_count": successes,
                "error_count": len(rows) - successes, "results": rows}


def create_app(*, hub=None, hub_factory=ModelHub, metrics_config_path=None, demo_db_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.hub = hub if hub is not None else hub_factory()
        app.state.demo_store = DemoStore(demo_db_path or DEFAULT_DEMO_DB_PATH)
        yield

    app = FastAPI(title="UIT-VSFC Lecturer Sentiment Demo", version="2.0.0", lifespan=lifespan)

    def current_hub():
        return app.state.hub

    @app.get("/", response_class=HTMLResponse)
    def serve_demo():
        if not WEB_DEMO.is_file():
            raise HTTPException(status_code=404, detail="web/demo.html not found")
        return HTMLResponse(content=WEB_DEMO.read_text(encoding="utf-8"))

    @app.get("/analyzer", response_class=HTMLResponse)
    def serve_legacy_analyzer():
        if not WEB_INDEX.is_file():
            raise HTTPException(status_code=404, detail="web/index.html not found")
        html = WEB_INDEX.read_text(encoding="utf-8")
        if "<body>" in html:
            html = html.replace("<body>", "<body>\n" + _ANALYZER_BACK_BAR, 1)
        return HTMLResponse(content=html)

    @app.get("/demo.js", include_in_schema=False)
    def demo_script():
        return Response((ROOT_DIR / "web/demo.js").read_text(encoding="utf-8"), media_type="application/javascript")

    @app.get("/batch.js", include_in_schema=False)
    def batch_script():
        return Response((ROOT_DIR / "web/batch.js").read_text(encoding="utf-8"), media_type="application/javascript")

    @app.get("/api/health")
    def health():
        selected = current_hub()
        return {
            "status": "ok" if any(i["available"] for i in selected.model_info.values()) else "degraded",
            "registry_version": selected.manifest.get("version"),
            "initialization_error": selected.initialization_error,
            "available_models": [m for m, i in selected.model_info.items() if i["available"]],
            "unavailable_models": [m for m, i in selected.model_info.items() if not i["available"]],
        }

    @app.get("/api/models")
    def list_models():
        selected = current_hub()
        default = next(
            (
                m
                for m in ("phobert_ens_ls_v2", "phobert_weighted", "logreg", "linear_svm")
                if selected.model_info.get(m, {}).get("available")
            ),
            None,
        )
        return {
            "default_model": default,
            "registry_manifest": selected.manifest,
            "models": list(selected.model_info.values()),
        }

    @app.get("/metrics", response_model=MetricsResponse)
    @app.get("/api/metrics", response_model=MetricsResponse)
    def metrics():
        return recorded_metrics(current_hub(), config_path=metrics_config_path)

    app.include_router(inference_router)
    app.include_router(demo_router)

    return app


app = create_app()

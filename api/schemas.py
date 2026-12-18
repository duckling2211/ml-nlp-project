"""Public single/batch prediction contracts and shared limits."""

from typing import Any, Literal
from pydantic import BaseModel, Field

MAX_BATCH_ROWS = 100
MAX_TEXT_LENGTH = 2000
MAX_CSV_BYTES = 1024 * 1024
ModelId = Literal["phobert_ens_ls_v2", "phobert_weighted", "logreg", "linear_svm"]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    model_id: ModelId = "logreg"
    top_k: int = Field(default=8, ge=1, le=25)
    abstain_threshold: float | None = Field(default=None, ge=0., le=1.)


class BatchRequest(BaseModel):
    texts: list[Any] = Field(min_length=1, max_length=MAX_BATCH_ROWS,
                            description="Original-order text items; invalid items receive row errors")
    model_id: ModelId = "logreg"
    explain: bool = False
    top_k: int = Field(default=8, ge=1, le=25)
    abstain_threshold: float | None = Field(default=None, ge=0., le=1.)


class ClassProbabilities(BaseModel):
    negative: float
    neutral: float
    positive: float


class PredictionDetails(BaseModel):
    label_id: Literal[0, 1, 2]
    label_en: Literal["negative", "neutral", "positive"]
    label_vi: str
    confidence: float
    confidence_space: str
    normalized_entropy: float
    needs_human_review: bool
    decision_probabilities: ClassProbabilities
    uncertainty_probabilities: ClassProbabilities
    probabilities: ClassProbabilities


class ModelLineage(BaseModel):
    model_version: str
    training_snapshot_id: str
    adjudication_sha256: str
    class_order: list[int]
    decision_probability_space: str


class PredictionResponse(BaseModel):
    text: str
    model_id: str
    model_name: str
    tau_neutral: float
    temperature_T: float
    lineage: ModelLineage
    calibration_version: str | None
    prediction: PredictionDetails
    explanation: dict[str, Any]
    latency_ms: float


class RowError(BaseModel):
    code: str
    reason: str


class BatchRow(BaseModel):
    row_index: int
    text: str | None
    status: Literal["ok", "error"]
    result: PredictionResponse | None = None
    error: RowError | None = None


class BatchResponse(BaseModel):
    model_id: str
    row_count: int
    success_count: int
    error_count: int
    results: list[BatchRow]


class ModelMetrics(BaseModel):
    model_id: str
    available: bool
    unavailable_reason: str | None
    metrics_status: Literal["verified", "unavailable"]
    reason: str | None
    evidence: dict[str, Any] | None


class MetricsResponse(BaseModel):
    registry_version: str | None
    models: list[ModelMetrics]

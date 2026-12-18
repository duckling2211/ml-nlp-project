"""Prediction aliases and bounded JSON/CSV batch routes."""

import csv
import io

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from api.schemas import (BatchRequest, BatchResponse, MAX_BATCH_ROWS, MAX_CSV_BYTES,
                         ModelId, PredictRequest, PredictionResponse)

# A field may exceed the per-text prediction limit and still receive a row error.
# Never read/parse more than the independently enforced 1 MiB file bound.
csv.field_size_limit(MAX_CSV_BYTES)
router = APIRouter()


def parse_csv(payload: bytes) -> list[str]:
    if len(payload) > MAX_CSV_BYTES:
        raise HTTPException(413, detail={"code": "csv_too_large", "reason": "CSV limit is 1 MiB"})
    try:
        decoded = payload.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
        header = next(reader, None)
        if header is None or header.count("text") != 1:
            raise ValueError("CSV requires exactly one text header (case sensitive)")
        column = header.index("text")
        texts = []
        for row in reader:
            if len(texts) == MAX_BATCH_ROWS:
                raise HTTPException(413, detail={"code": "too_many_rows", "reason": "CSV limit is 100 data records"})
            if len(row) > len(header):
                raise ValueError("CSV record has more fields than its header")
            texts.append(row[column] if column < len(row) else "")
        if not texts:
            raise ValueError("CSV has no data records")
        return texts
    except (UnicodeDecodeError, csv.Error, ValueError) as exc:
        raise HTTPException(422, detail={"code": "invalid_csv", "reason": str(exc)}) from exc


@router.post("/predict", response_model=PredictionResponse)
@router.post("/api/predict", response_model=PredictionResponse)
def predict(req: PredictRequest, request: Request):
    text = req.text.strip()
    if not text:
        raise HTTPException(422, detail="Text must not be blank")
    return request.app.state.hub.predict_one(text, req.model_id, req.top_k, req.abstain_threshold)


@router.post("/predict/batch", response_model=BatchResponse)
@router.post("/api/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest, request: Request):
    return request.app.state.hub.predict_batch(req.texts, req.model_id, explain=req.explain,
                                              top_k=req.top_k, abstain_threshold=req.abstain_threshold)


@router.post("/predict/batch/csv", response_model=BatchResponse)
@router.post("/api/predict/batch/csv", response_model=BatchResponse)
async def predict_csv(request: Request, file: UploadFile = File(...), model_id: ModelId = Form("logreg")):
    try:
        hub = request.app.state.hub
        hub.require_available(model_id)
        payload = await file.read(MAX_CSV_BYTES + 1)
        texts = parse_csv(payload)
        return await run_in_threadpool(hub.predict_batch, texts, model_id)
    finally:
        await file.close()

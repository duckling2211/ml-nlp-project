# batch-sentiment-demo Specification

## Purpose

Enable bounded multi-row sentiment inference and a CSV demo that preserves row identities and the existing frozen single-text prediction contract.

## Requirements

### Requirement: Compatible prediction routes
The service SHALL support POST `/predict` and the existing POST `/api/predict` with identical single-text behavior. It SHALL support POST `/predict/batch` and `/api/predict/batch` with one selected model and 1–100 items. Valid items SHALL use the same label, class order, frozen threshold, calibration semantics and model lineage as single-text inference. The response SHALL preserve input order and assign an original zero-based row_index to every item, including duplicates and invalid rows.

#### Scenario: Batch matches single prediction
- **WHEN** a valid sentence is submitted alone and within a batch for the same model
- **THEN** its label, probabilities and lineage agree within the documented floating-point tolerance

#### Scenario: Mixed valid and invalid items
- **WHEN** a batch contains blank text or text longer than 2,000 characters alongside valid items
- **THEN** invalid items carry structured per-row validation errors and valid items retain their original positions and predictions

#### Scenario: Unavailable selected model
- **WHEN** a request selects a configured unavailable model
- **THEN** the whole request returns HTTP 503 with its reason before processing rows

### Requirement: Bounded UTF-8 CSV ingestion
POST `/predict/batch/csv` SHALL accept at most 1 MiB of UTF-8 CSV, allowing a UTF-8 BOM and requiring exactly one `text` column. The service SHALL support quoted commas, quoted newlines and CRLF/LF records. Extra columns SHALL be ignored. It SHALL reject malformed encoding/CSV, missing or duplicate text headers with HTTP 422, and payloads over the byte or 100-row limit with HTTP 413. Valid CSV records SHALL follow the same per-row validation and identity rules as JSON batches. Headers SHALL not count toward the row limit; row_index SHALL refer to parsed data records.

#### Scenario: Quoted Vietnamese CSV
- **WHEN** UTF-8 CSV contains BOM, Vietnamese accents, quoted commas/newlines and duplicate sentences
- **THEN** decoded texts are predicted in record order with distinct row_index values

#### Scenario: Oversized or malformed upload
- **WHEN** CSV exceeds a configured limit or is malformed
- **THEN** the service rejects it before model inference and reports the relevant limit or validation error

### Requirement: CSV demo and safe export
The web demo SHALL allow choosing an available model, uploading CSV, viewing ordered per-row results/errors and downloading a UTF-8 result CSV. It SHALL expose loading, limit, empty-result and unavailable-model states and prevent duplicate submissions while a request is pending. User text SHALL render as text nodes. Exported user-controlled cells that could be interpreted as spreadsheet formulas SHALL be neutralized, with this transformation documented; original JSON text SHALL remain unchanged.

#### Scenario: CSV upload end to end
- **WHEN** a user uploads valid CSV and submits an available model
- **THEN** a result preview and downloadable CSV preserve row identities, labels, confidence, model version and row errors

#### Scenario: Untrusted exported text
- **WHEN** text contains markup or a spreadsheet formula prefix
- **THEN** the preview renders literal text and the CSV export does not create an active formula

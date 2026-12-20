# scientific-model-report Specification

## Purpose

Produce an editable, reproducible Vietnamese model report whose scientific claims and figures remain traceable to approved project evidence.

## Requirements

### Requirement: Six-section scientific report
The report SHALL cover problem introduction, data/preprocessing, three-model selection and architecture, training configuration, experimental results, and discussion/error analysis/comparison. It SHALL cite scientific sources, place captions below figures and titles/units above tables, and distinguish train/dev/test populations and decision rules.

#### Scenario: Complete report structure
- **WHEN** the report is built from validated evidence
- **THEN** the PDF contains all six sections, numbered/cited figures and tables, and a bibliography

#### Scenario: IEEE article presentation
- **WHEN** the report is exported
- **THEN** it uses IEEE conference A4 two-column presentation, a Times-compatible serif body, Abstract (or Vietnamese Tóm tắt) and Index Terms, Roman main-section and table numbering, lettered subsections, and numerical IEEE citations

### Requirement: Traceable evidence without final-test replay
Every quantitative report claim SHALL reference an approved artifact identity and digest. Missing/incompatible evidence SHALL fail validation or be explicitly excluded and recorded as a limitation. Unverified supplementary submissions MUST NOT appear as verified findings. Building the report MUST NOT train models, alter thresholds, access raw test rows or rerun final-test inference; frozen artifacts and the consumed ledger SHALL remain unchanged.

#### Scenario: Mismatched metric source
- **WHEN** a recorded metric has an incompatible model, threshold or source digest
- **THEN** it is not published as an approved result and validation identifies the mismatch

#### Scenario: Read-only report build
- **WHEN** a report is assembled from existing metrics, figures and approved error-analysis examples
- **THEN** the frozen source digests and ledger remain unchanged and no prediction is regenerated

### Requirement: Reproducible build and honest conformance
The repository SHALL supply editable source, bibliography, a documented pinned build environment and a command producing report/model_report.pdf without model weights. A build manifest SHALL identify input hashes and tool versions. Missing original rubric material SHALL be recorded explicitly; full conformity to ml-model.pdf MUST NOT be claimed until that document has been inspected and checked.

#### Scenario: Clean build
- **WHEN** the documented build runs with the same supported tools and validated inputs
- **THEN** it produces a readable PDF with consistent content, resolved references and recorded build provenance

#### Scenario: Original rubric unavailable
- **WHEN** ml-model.pdf is unavailable
- **THEN** the report identifies the user-supplied six-part rubric as its baseline and leaves original-document conformance unverified

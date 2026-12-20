## Why

T1–T4 results are distributed across technical notes, figures and frozen artifacts, but the repository has no report source or final model_report.pdf. T4.2 needs one traceable six-part Vietnamese scientific report that distinguishes verified locked results from unverified supplementary submissions.

## What Changes

- Add editable report source, bibliography and a documented PDF build producing report/model_report.pdf.
- Assemble the six sections from the supplied report rubric, with traceable data/model/configuration/results tables and cited figures.
- Validate source identities and keep historical test results and ledger unchanged; do not regenerate model predictions.
- Add evidence-backed discussion of convergence, imbalance, overfitting/underfitting and concrete error examples.
- Record missing rubric/evidence inputs and prevent an unqualified final-compliance claim when checks remain unresolved.

## Capabilities

### New Capabilities
- `scientific-model-report`: Reproducible report assembly, evidence lineage, six-section structure and publication validation.

### Modified Capabilities

None; existing data, diagnostics, inference and final-test contracts remain authoritative.

## Impact

Adds report source/bibliography, a read-only evidence adapter/build command and validation documentation/tests. Uses existing docs/figures, tables and frozen results. No training, new labels, threshold tuning or final-test inference. The original ml-model.pdf is not present in the inspected repository: use the six-part rubric supplied in the conversation as the explicit baseline and record final PDF-rubric verification as pending until the original is available. PR #12 currently still reports OPEN remotely; this proposal does not assume it merged.

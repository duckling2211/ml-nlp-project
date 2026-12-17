## MODIFIED Requirements

### Requirement: Provenance and fitting isolation
The experiment system SHALL require approved T1.1 split/adjudication provenance, retain original split identities and use seed 42. Vocabulary, document frequencies, learned feature transforms, class weights, classifier fitting and probability calibration MUST use train data only. Dev SHALL be used only for selection and reporting. Experiments MUST NOT load test examples or labels. Stale adjudication/provenance, invalid labels or unapproved overlap policy SHALL prevent experiment publication. Every adjudication SHALL match its original split, row index, original label and NFC sentence SHA-256 before fitting. Every published model and metric SHALL identify the exact approved training snapshot and adjudication-log digest. Changes to adjudications SHALL create a distinct snapshot identity and MUST NOT rewrite the provenance of existing frozen artifacts.

#### Scenario: Held-out token does not enter vocabulary
- **WHEN** a token occurs only in dev and an experiment is run
- **THEN** that token is absent from the fitted vocabulary and training-derived IDF statistics

#### Scenario: Unverified adjudication
- **WHEN** the log requests decisions that cannot be matched to source rows and the manifest is stale
- **THEN** the experiment fails with an actionable provenance error before fitting or exporting successful metrics

#### Scenario: Copied sentence hash
- **WHEN** an adjudication references a valid row but carries the hash of a different sentence
- **THEN** validation fails before fitting or publication and identifies the mismatching row

#### Scenario: Approved training snapshot changes
- **WHEN** approved adjudications are corrected and a new training snapshot is materialized
- **THEN** the snapshot has a distinct identity and existing frozen models and reports retain their original provenance

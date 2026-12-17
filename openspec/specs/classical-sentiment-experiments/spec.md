# classical-sentiment-experiments Specification

## Purpose

Train and compare reproducible classical sentiment baselines using only approved training data for fitting and validation data for model selection and downstream probability exports.

## Requirements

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

### Requirement: Dev-selected linear baselines
The system SHALL evaluate TF-IDF 1–3 grams with `min_df >= 2` and sublinear term frequency, both with and without discourse features. It SHALL search L2 Logistic Regression with lbfgs and C in {0.1, 1.0, 10.0}, including configured unweighted/balanced alternatives, and balanced Linear SVM with C in {0.1, 1.0, 10.0}. Candidate selection SHALL maximize dev Macro-F1 with fixed labels [0,1,2] and deterministic ties. It SHALL record Accuracy, Macro-F1, per-class precision/recall/F1/support and convergence status for every candidate. Final selected pipelines SHALL remain fitted on train only.

#### Scenario: Reproducible selection
- **WHEN** the same approved data/configuration and seed are used twice
- **THEN** the same candidate is selected and its parameters and tie rule are saved in `configs/linear_best.yaml`

### Requirement: Controlled special-token ablations
The system SHALL compare keep/drop/normalize special-token policies crossed with discourse disabled/enabled for both model families under identical splits, grids and metric definitions. It SHALL publish all candidate results and winners in `artifacts/experiments/linear_dev_metrics.json` and `artifacts/experiments/ablation_matrix.csv`, with provenance and no fabricated performance claims.

#### Scenario: Ablation comparison
- **WHEN** the ablation experiment completes
- **THEN** each result identifies its model family, token policy, discourse setting, hyperparameters, train/dev sample counts and dev scores

### Requirement: Aligned probabilities and persistent inference
The system SHALL persist selected fitted pipelines and export dev `y_true`, original zero-based `idx`, `probs_logreg` and `probs_linear_svm` in `artifacts/predictions/linear_dev_probs.npz`. Probability columns SHALL be [0 negative,1 neutral,2 positive], finite, non-negative and sum to one per row. SVM calibration SHALL use train-only folds with preprocessing fit inside each fold; duplicate train texts SHALL remain in the same fold. Sidecar metadata SHALL identify dataset, configuration, calibration and model versions. Serialized pipelines SHALL reproduce the exported predictions and expose feature names and linear decision scores for explanations.

#### Scenario: T2.3 handoff
- **WHEN** downstream threshold evaluation reads the exported probabilities alongside aligned PhoBERT probabilities
- **THEN** labels and original row indices agree and each model supplies a valid (n_dev,3) probability array

#### Scenario: Calibration cannot be fitted
- **WHEN** there are insufficient independent train groups for the requested calibration folds
- **THEN** the run fails clearly rather than using dev or test labels for calibration

### Requirement: Honest classical learning curves
The system SHALL export train-size learning curves for each selected family using deterministic nested stratified train subsets and the unchanged dev set. Each point SHALL refit the complete pipeline only on its subset and report actual sample/class counts, train/dev Accuracy and Macro-F1, convergence and elapsed time. Infeasible sizes SHALL be reported explicitly. Classical curves MUST NOT be presented as PhoBERT epoch losses.

#### Scenario: Learning-curve subset isolation
- **WHEN** a vocabulary term exists only outside a selected train subset
- **THEN** that point's fitted feature vocabulary excludes the term and its record identifies the actual subset used

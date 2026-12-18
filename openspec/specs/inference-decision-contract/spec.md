# inference-decision-contract Specification

## Purpose

Ensure deployed sentiment predictions obey the same frozen decision semantics as evaluation and expose model availability accurately from local resources.

## Requirements

### Requirement: Frozen decision parity
Serving and evaluation SHALL interpret probability columns as [0 negative, 1 neutral, 2 positive]. They SHALL select neutral when its probability is greater than or equal to the frozen neutral threshold; otherwise they SHALL select the more probable polar class, selecting negative on a polar tie. They MUST reject malformed probability arrays and invalid thresholds rather than return an arbitrary label.

#### Scenario: Neutral argmax below threshold
- **WHEN** probabilities are [0.40, 0.45, 0.15] and the frozen threshold is 0.51
- **THEN** both serving and evaluation select negative

#### Scenario: Threshold boundary
- **WHEN** neutral probability equals the frozen threshold
- **THEN** serving and evaluation select neutral

#### Scenario: Polar tie
- **WHEN** neutral probability is below threshold and negative and positive probabilities are equal
- **THEN** serving and evaluation select negative

#### Scenario: Invalid probabilities
- **WHEN** probabilities have an invalid shape, nonfinite values, negative entries or a sum outside the documented normalization tolerance
- **THEN** inference fails with an actionable validation error

### Requirement: Explicit calibration and decision lineage
Each served model SHALL identify its model version, training snapshot, class order, threshold, decision probability space and optional calibration version. Existing frozen thresholds SHALL continue to operate in their original probability space. If uncertainty probabilities are separately calibrated, responses SHALL distinguish them from decision probabilities and describe confidence as the uncertainty probability for the returned label. Missing or incompatible decision metadata SHALL prevent that model from serving predictions.

#### Scenario: Calibration changes probability magnitudes
- **WHEN** uncertainty calibration changes probabilities across a frozen threshold
- **THEN** the prediction still uses the original frozen decision space and the response identifies both probability meanings

#### Scenario: Incompatible registry metadata
- **WHEN** a registry declares an unsupported class order or lacks a required decision-space identity
- **THEN** the affected model is unavailable with an actionable reason

### Requirement: Local model availability
The service SHALL report a model as available only when its required local configuration, tokenizer or feature resources and complete supported weights are present and load successfully. Missing resources SHALL keep the affected model unavailable without implicit network downloads or preventing other valid models from serving. Prediction requests for an unavailable configured model SHALL return HTTP 503 with a structured reason.

#### Scenario: Empty checkpoint directory
- **WHEN** a configured checkpoint directory exists but contains no supported weight files
- **THEN** the model is unavailable and service startup can still complete

#### Scenario: Incomplete sharded checkpoint
- **WHEN** a supported weight index references a missing shard
- **THEN** the model remains unavailable and its reason identifies incomplete local resources

#### Scenario: Available alternative
- **WHEN** one configured model is unavailable and another has complete valid local resources
- **THEN** requests for the unavailable model return HTTP 503 and the valid model remains usable

### Requirement: Durable final test evaluation consumption
The official final-test evaluator SHALL reserve a repository-scoped durable ledger atomically before reading test examples or labels. Completed, failed, interrupted or unreadable reservations SHALL prevent a subsequent evaluation before test access, regardless of output paths, thresholds or working directory. Existing frozen test artifacts SHALL prevent evaluation when the ledger is missing. Historical final-test results SHALL be imported as consumed metadata without rerunning inference or rewriting those results. The evaluation CLI MUST NOT expose a force or reset option.

#### Scenario: Repeated evaluation with changed arguments
- **WHEN** a final-test evaluation has already been reserved and another call changes thresholds or output paths
- **THEN** the evaluator fails before reading test data and preserves the existing outputs

#### Scenario: Concurrent and interrupted evaluations
- **WHEN** concurrent calls attempt the first reservation or an earlier process stops after reserving
- **THEN** at most one call may access test data and the interrupted reservation remains consumed

#### Scenario: Historical evaluation already exists
- **WHEN** final-test results predate the durable ledger
- **THEN** their identity and digests are sealed as already consumed and no new inference is performed

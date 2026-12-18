## 1. Establish integration and regression evidence

- [x] 1.1 Recheck remote PR #6/#7 heads and develop, select a local integration branch, and record exact source revisions without remote merge, commit or push.
- [x] 1.2 Capture frozen artifact digests and add failing fixtures for copied adjudication hashes, below-threshold neutral argmax and empty checkpoint directories.

## 2. Repair approved training provenance

- [x] 2.1 Verify each candidate adjudication against original split/index, NFC sentence hash, original label and approval evidence; correct hashes only for approved decisions and explicitly block unapproved entries.
- [x] 2.2 Publish distinct candidate training snapshot identity and parent/digest metadata without changing historical frozen artifact provenance.
- [x] 2.3 Verify mismatched source rows fail before fitting and approved snapshot changes preserve original frozen artifact digests.

## 3. Align frozen inference decisions

- [x] 3.1 Extract and reuse a lightweight validated frozen decision rule in evaluation and serving, preserving threshold boundaries, class order and polar ties.
- [x] 3.2 Add registry decision-space and calibration lineage validation plus an explicit verified legacy compatibility mapping where supported.
- [x] 3.3 Distinguish decision probabilities from calibrated uncertainty probabilities and report confidence for the returned label; test parity and malformed inputs without retuning thresholds.

## 4. Make local availability reliable

- [x] 4.1 Validate actual supported weight files, complete shard indexes and required local model assets; use local-only loading and per-model failure isolation.
- [x] 4.2 Introduce injectable app/model initialization and structured HTTP 503 responses for unavailable models.
- [x] 4.3 Test empty and incomplete checkpoints, loader failures, missing metadata and continued serving by a valid alternative with lightweight fixtures.

## 5. Verify and hand off

- [x] 5.1 Run focused data, evaluator and API regression tests, then required pytest where dependencies permit; document dependency blockers separately and confirm frozen artifact digests remain unchanged.
- [x] 5.2 Publish before/after review evidence and registry migration notes, explicitly identifying historical reports and any blocked candidate snapshot; leave commit and push to the user.

# Validation record — 2026-12-19

- Baseline: `develop` at `b2e48ce` (initial); integrated current `develop` at `272e411`
  before the final rebuild; task branch
  `feat/T4.2-reproducible-model-report`.
- PR #12 was subsequently merged into `develop`; its spec/archive publication
  is now included in the integration baseline.
- Local full suite: **279 passed**, one existing FastAPI/Starlette TestClient
  deprecation warning, Python 3.12.16 on macOS. Ten report test cases cover isolated
  builds without datasets/weights, repeatable output hashes in one environment,
  missing/modified evidence, model thresholds, selected error labels, epoch
  consistency, forbidden inputs, unresolved references and modified fonts.
- `openspec validate reproducible-model-report --strict`: passed.
- PDF build: **4 pages**, no Typst errors or warnings. IEEE conference A4 two-column layout with bundled Times-compatible serif. All pages rendered via
  Poppler and visually inspected; Vietnamese glyphs, figure captions below,
  table titles/units above, references and margins checked. Localized Tóm tắt (or Abstract) and Index Terms appear on the first
  page; rendered text positions verify both columns, and font resources verify
  the bundled Termes family. Curves were also
  inspected at full page resolution; they remain available as original PNGs
  for closer examination.
- Frozen preservation: all **48 tracked** paths in the captured artifact/data/
  registry baseline are unchanged relative to `b2e48ce`; approved report input
  bytes also match the captured digests. Raw test text/snapshot are excluded
  from the report builder; preservation checks use Git's unchanged-tree diff
  rather than reopening those rows. No training, threshold search, new test
  inference, ledger reset or model weight loading was performed for the report.
- CI installs pinned report dependencies and runs these checks on Ubuntu and
  Windows. Remote execution is recorded by the PR checks, separately from the
  local results above; cross-platform PDF byte identity is not asserted.

Closure — 2026-12-19: PR #13 received APPROVED review (duckling2211, “LGTM”)
and merged as `fc5d9db2c134080e19a50343b6e513e5162d202f`. Ubuntu and Windows
checks passed on the final PR head. Task 4.3 is complete. The merged review
records `ml-model_3.pdf` as available/reviewed with content complete and minor
items deferred (`report/rubric_status.json`); those deferred items remain explicit.
Earlier local test/layout notes above describe their recorded verification run.
No scientific artifact or PDF was changed by spec sync/archive.

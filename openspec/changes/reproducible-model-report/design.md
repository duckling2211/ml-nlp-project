## Context

Baseline develop is b2e48ce, with T3.2 native PhoBERT diagnostics and T4.1 serving integrated. Report material exists in docs/T1.2–T4.1 notes, tables, figures and frozen JSON/CSV artifacts; report/ is absent. PR #12's spec/archive publication still reports OPEN remotely at proposal time. The original ml-model.pdf was not found in the repository.

## Goals / Non-Goals

Goals: one six-section Vietnamese report with editable source, trustworthy evidence and a repeatable PDF build independent of model weights.

Non-goals: rerunning experiments, tuning thresholds, approving candidate labels, regenerating test predictions or treating unverified calibration/OOF/XAI submissions as new certified results.

## Decisions

Use Typst source under report/ with a pinned compiler and bundled or explicitly pinned Vietnamese-capable fonts. A small Python evidence adapter emits a validated presentation-data JSON plus input manifest. This avoids copying numerical values into narrative templates and avoids requiring weights/GPU/network for routine rebuilds. Prefer existing approved figures over rebuilding plots; a missing required figure is an actionable input failure, not permission to run inference.

Use approved split/adjudication identities, training logs, architecture tables and sealed three-model metrics as sources. Map each table/quantitative claim to source path, identity and digest. Reuse an explicit list of approved error-analysis examples; do not open the raw test split or the entire locked text snapshot. Supplementary reports lacking generator/provenance evidence are excluded from main findings and listed as limitations where relevant. Interpret dev optimism and class imbalance conservatively; never infer absence of overfitting from multi-seed stability alone.

Organize source into the six requested sections, with reusable table/figure caption functions, bibliography keys and a claim-to-source map. Resolve bibliographic details against primary sources during implementation. Validate unresolved citations, missing captions, table units, source identity mismatches and missing assets. Inspect exported PDF pages for overflow, Vietnamese glyphs and caption/table placement; structural checks alone cannot certify layout.

Use the six-part rubric already supplied by the user as the build baseline. Create a conformance checklist whose original-PDF status remains pending until ml-model.pdf is supplied or located. Its absence does not prevent a clearly labeled draft build, but prevents a final full-rubric compliance claim. No invented rubric requirements are added.

## Risks / Trade-offs

- Historical result submissions have uneven provenance → include only validated sources in main claims; surface evidence gaps explicitly.
- Font/compiler differences affect layout → pin versions/fonts and record them in the build manifest; require content/layout reproducibility, not unexplained PDF byte identity.
- Scientific wording may overstate observational evidence → separate measured results, hypotheses and limitations and request teammate editorial review.
- Original rubric is missing → preserve a pending conformance status and reconcile the final checklist when available.

## Migration Plan

Create a task branch from current develop, inventory approved evidence and capture frozen hashes. Add source/data adapter/build instructions, assemble and validate the draft PDF, then obtain scientific/layout review before release. Keep report build separate from inference/test-evaluation commands. Rollback removes report-generation additions without changing source artifacts, models or serving behavior.

## User amendment: IEEE presentation

The user requested an IEEE rewrite after reviewing the initial draft. Use an IEEE conference A4 two-column article with a full-width title/authors, 10 pt Times-compatible TeX Gyre Termes 2.004, Abstract and Index Terms, Roman main sections and table numbers, lettered subsections, restrained tables and IEEE numerical references. Preserve all evidence checks; move operational/draft-status notes to accompanying documentation. Regenerate compact publication panels only from pinned CSV logs, without running models. The implementation remains Typst and does not claim to use the IEEEtran LaTeX class.

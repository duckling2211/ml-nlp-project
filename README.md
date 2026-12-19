# Vietnamese Student Feedback Sentiment Analysis (`ml-nlp-project`)

An end-to-end NLP sentiment analysis system built on the **UIT-VSFC** dataset (lecturer evaluation subset, `topic == 0`) powering a "Rate My Professor"-style review analyzer.

## Models & Methodology

We benchmark three distinct model families under a strict train/validation/test leakage guard (`seed=42`):
1. **TF-IDF + Logistic Regression** (L2-regularized linear baseline with discourse markers)
2. **TF-IDF + Linear SVM** (class-weighted margin classifier)
3. **PhoBERT-base-v2** (`vinai/phobert-base-v2` fine-tuned with AdamW, linear warmup, and class-imbalance loss comparison)

## Repository Structure

```text
ml-nlp-project/
├── configs/          # Experiment and hyperparameter YAML configs
├── data/             # UIT-VSFC splits (train/, dev/, test/) and processed manifests
├── output_eda/       # Exploratory Data Analysis figures, N-gram tables, and stats
├── src/              # Modular ML pipeline (data, features, models, experiments, eval, explain)
├── artifacts/        # Saved metrics, ROC curves, epoch logs, and error cases
├── models/registry/  # Versioned champion & fast-inference model artifacts
├── docs/             # Architecture diagrams, learning curves, and comparison tables
├── report/           # Editable Vietnamese report, PDF and reproducible build manifest
├── tests/            # Automated unit and API contract tests
├── api/              # FastAPI inference service
├── web/              # Interactive review analyzer frontend
└── eda.py            # Standalone Exploratory Data Analysis script
```

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/Scripts/activate   # Git Bash (Windows)
# .\.venv\Scripts\Activate.ps1  # Windows PowerShell
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

# 2. Reproduce Exploratory Data Analysis
python eda.py

# 3. Generate verified dataset splits manifest
python -m src.data.dataset

# 4. Run test suite
pytest
```

## Git Workflow

The [model report](report/model_report.pdf) is a draft pending teammate review
and reconciliation with the original `ml-model.pdf`. See the
[offline report build instructions](report/README.md) before rebuilding it;
report generation does not rerun the locked test evaluation.

- `main`: Protected release branch containing verified milestones and reports.
- `develop`: Integration branch for completed features.
- `feat/<task-id>-<slug>`: Short-lived feature branches merged via Pull Request.

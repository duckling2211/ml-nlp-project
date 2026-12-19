"""Report generation must work with saved evidence only, without any datasets/weights."""
import json
import shutil
from pathlib import Path

import pytest

from report.build_report import build
from src.reporting.evidence import assemble, digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def report_root(tmp_path):
    inventory = json.loads((ROOT / "report/evidence_sources.json").read_text(encoding="utf-8"))
    paths = set(inventory["sources"])
    appendix_meta = json.loads((ROOT / "artifacts/diagnostics_v1_appendix/appendix_v1_summary.json").read_text(encoding="utf-8"))
    paths.update(appendix_meta.get("inputs_sha256", {}))
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "report").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pdf" and "generated" not in p.parts)
    paths.update(("src/reporting/evidence.py", "src/reporting/figures.py", "api/metrics_evidence.py", "src/data/training_snapshot.py"))
    for relative in paths:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return tmp_path


def repin(root, path):
    config = root / "report/evidence_sources.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    data["sources"][path] = digest(root / path)
    config.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("abstract_label", ["Abstract", "Tóm tắt"])
def test_build_without_datasets_weights_or_inference(report_root, monkeypatch, abstract_label):
    source = report_root / "report/main.typ"
    source.write_text(source.read_text(encoding="utf-8").replace("Tóm tắt—", f"{abstract_label}—"), encoding="utf-8")
    original = Path.open

    def guarded(path, *args, **kwargs):
        value = str(path).replace("\\", "/")
        if any(part in value for part in ("locked_test_snapshot", "/data/processed/", "/data/raw/", "/checkpoints/")) or path.suffix in {".safetensors", ".joblib"}:
            pytest.fail(f"Report accessed forbidden input: {path}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    import socket
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("Report attempted network access"))
    before = {p: digest(report_root / p) for p in json.loads((report_root / "report/evidence_sources.json").read_text())["sources"]}
    manifest = build(report_root)
    assert manifest["pages"] >= 3
    from pypdf import PdfReader
    first = PdfReader(report_root / "report/model_report.pdf").pages[0]
    text = first.extract_text()
    assert ("Abstract" in text or "Tóm tắt" in text) and "Index Terms" in text
    # Check actual rendered positions, not just the template's column declaration.
    body_x = []
    first.extract_text(visitor_text=lambda t, cm, tm, font, size: body_x.append(cm[4])
                       if t.strip() and size == 10 else None)
    assert sum(35 < x < 65 for x in body_x) > 10
    assert sum(300 < x < 330 for x in body_x) > 10
    assert all("TeXGyreTermes" in str(font.get_object()["/BaseFont"])
               for font in first["/Resources"]["/Font"].values())
    assert manifest["inputs"] == before
    assert manifest["inputs"] == {p: digest(report_root / p) for p in before}
    assert {m["id"] for m in manifest["models"]} == {"logreg", "linear_svm", "phobert_weighted"}
    assert build(report_root)["outputs"] == manifest["outputs"]


@pytest.mark.parametrize("path", ["docs/figures/confusion_matrix_test.png", "artifacts/eval/test_evaluation_ledger.json"])
def test_missing_or_modified_input_fails(report_root, path):
    target = report_root / path
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        assemble(report_root)
    target.unlink()
    with pytest.raises(FileNotFoundError):
        assemble(report_root)


def test_repin_does_not_bypass_model_threshold_seal(report_root):
    path = "configs/inference.json"
    target = report_root / path
    data = json.loads(target.read_text(encoding="utf-8"))
    data["models"]["logreg"]["tau_neutral"] = 0.99
    target.write_text(json.dumps(data), encoding="utf-8")
    repin(report_root, path)
    with pytest.raises(ValueError, match="Unverified historical metrics"):
        assemble(report_root)


def test_error_example_is_checked_against_saved_predictions(report_root):
    path = "artifacts/error_analysis/test_error_cases.json"
    target = report_root / path
    data = json.loads(target.read_text(encoding="utf-8"))
    data["errors"][0]["y_true"] = 0
    target.write_text(json.dumps(data), encoding="utf-8")
    repin(report_root, path)
    with pytest.raises(ValueError, match="labels differ"):
        assemble(report_root)


def test_epoch_claims_must_match_summary(report_root):
    path = "artifacts/experiments/phobert_epoch_logs.csv"
    target = report_root / path
    target.write_text(target.read_text().replace("0.846206", "0.999999"))
    repin(report_root, path)
    with pytest.raises(ValueError, match="summary differs"):
        assemble(report_root)


def test_forbidden_inventory_entry_rejected_before_read(report_root):
    config = report_root / "report/evidence_sources.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    data["sources"]["artifacts/predictions/locked_test_snapshot.json"] = "0" * 64
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Forbidden report input"):
        assemble(report_root)


def test_unresolved_citation_rejected(report_root):
    source = report_root / "report/main.typ"
    source.write_text(source.read_text(encoding="utf-8") + "\n@not-a-real-source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="compilation"):
        build(report_root)


def test_modified_font_rejected(report_root):
    font = report_root / "report/fonts/texgyretermes-regular.otf"
    font.write_bytes(font.read_bytes() + b" ")
    with pytest.raises(ValueError, match="font digest mismatch"):
        build(report_root)


@pytest.mark.parametrize("dep_path", [
    "artifacts/predictions/linear_dev_probs.npz",
    "artifacts/predictions/phobert_dev_probs.npz",
    "artifacts/predictions/phobert_dev_probs.meta.json",
    "artifacts/experiments/phobert_sensitivity.json",
])
def test_appendix_tampered_or_missing_dependency_fails(report_root, dep_path):
    """P2 regression: modifying or deleting any appendix-only dependency must fail."""
    target = report_root / dep_path
    target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Appendix input digest mismatch"):
        assemble(report_root)
    target.unlink()
    with pytest.raises(ValueError, match="Appendix input file missing"):
        assemble(report_root)


def test_appendix_missing_required_input_key_fails(report_root):
    """P2 regression: dropping a required key from appendix inputs_sha256 must fail."""
    ap_rel = "artifacts/diagnostics_v1_appendix/appendix_v1_summary.json"
    ap_path = report_root / ap_rel
    data = json.loads(ap_path.read_text(encoding="utf-8"))
    data["inputs_sha256"].pop("artifacts/predictions/phobert_dev_probs.npz")
    ap_path.write_text(json.dumps(data), encoding="utf-8")
    repin(report_root, ap_rel)
    with pytest.raises(ValueError, match="missing required keys"):
        assemble(report_root)

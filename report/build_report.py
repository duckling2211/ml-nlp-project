"""Offline build: python -m report.build_report (from repository root)."""
import argparse
import datetime
import importlib.metadata
import json
from pathlib import Path

from src.reporting.evidence import assemble, digest
from src.reporting.figures import plot_panels

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def validate_pdf(path, root=ROOT):
    from pypdf import PdfReader
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() for page in reader.pages)
    sections = json.loads((Path(root) / "report/rubric_status.json").read_text(encoding="utf-8"))["sections"]
    for title in sections + ["Tài liệu tham khảo", "Index Terms", "Trịnh Tấn Phát"]:
        if title.casefold() not in text.casefold():
            raise ValueError(f"Missing PDF content: {title}")
    if not any(label.casefold() in text.casefold() for label in ("Abstract", "Tóm tắt")):
        raise ValueError("Missing PDF content: Abstract / Tóm tắt")
    if "\ufffd" in text or "??" in text:
        raise ValueError("Unresolved reference or replacement glyph in PDF")
    if not 3 <= len(reader.pages) <= 12:
        raise ValueError("Unexpected report page count")
    return len(reader.pages)


def build(root=ROOT):
    import typst
    root = Path(root)
    for name, expected in (("typst", "0.15.2"), ("pypdf", "7.4.1")):
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"Install report/requirements.txt: {name}=={expected} required")
    evidence = assemble(root)
    folder = root / "report"
    fonts = json.loads((folder / "font_hashes.json").read_text(encoding="utf-8"))
    for name, sha in fonts.items():
        if Path(name).name != name or digest(folder / "fonts" / name) != sha:
            raise ValueError(f"Bundled font digest mismatch: {name}")
    generated = folder / "generated"
    generated.mkdir(exist_ok=True)
    write_json(generated / "data.json", evidence)
    panels = plot_panels(evidence, generated)
    output = folder / "model_report.pdf"
    # A constant timestamp and bundled fonts remove host clock/font dependencies.
    try:
        _, warnings = typst.compile_with_warnings(str(folder / "main.typ"), output=str(output), root=str(root),
                      font_paths=[str(folder / "fonts")], ignore_system_fonts=True,
                      timestamp=datetime.datetime(2026, 12, 19, tzinfo=datetime.timezone.utc))
    except typst.TypstError as exc:
        raise ValueError(f"Typst compilation failed: {exc.diagnostic}") from exc
    if warnings:
        raise ValueError(f"Typst compilation warnings: {warnings}")
    pages = validate_pdf(output, root)
    local = ["report/main.typ", "report/references.bib", "report/build_report.py", "src/reporting/figures.py",
             "src/reporting/evidence.py", "api/metrics_evidence.py", "src/data/training_snapshot.py",
             "report/evidence_sources.json", "report/rubric_status.json", "report/requirements.txt", "report/font_hashes.json"]
    local += [p.relative_to(root).as_posix() for p in sorted((folder / "fonts").iterdir()) if p.is_file()]
    manifest = {"schema_version": 1, "build_timestamp_utc": "2026-12-19T00:00:00Z",
                "tools": {name: importlib.metadata.version(name) for name in ("typst", "pypdf", "numpy", "matplotlib")},
                "layout": "IEEE conference A4, two columns, Times-compatible 10 pt; Typst implementation",
                "font_policy": "Bundled TeX Gyre Termes 2.004; system fonts disabled",
                "inputs": evidence["sources"], "build_sources": {p: digest(root / p) for p in local},
                "evaluation_id": evidence["evaluation_id"],
                "models": [{k: m[k] for k in ("id", "model_version", "training_snapshot_id", "decision_rule")} for m in evidence["models"]],
                "claim_sources": evidence["claim_sources"], "excluded": evidence["excluded"],
                "limitations": evidence["limitations"], "pages": pages,
                "outputs": {"report/model_report.pdf": digest(output), "report/generated/data.json": digest(generated / "data.json")}}
    manifest["outputs"].update({p.relative_to(root).as_posix(): digest(p) for p in panels})
    # Revalidate sources after compilation; compilation must have no side effects on evidence.
    if assemble(root) != evidence:
        raise ValueError("Report evidence changed during build")
    write_json(folder / "build_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    result = assemble(ROOT) if args.validate_only else build()
    print("Evidence validated" if args.validate_only else f"Built report/model_report.pdf ({result['pages']} pages)")

"""Only synthetic fixtures may reserve new test evaluations in these tests."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Barrier

import numpy as np
import pandas as pd
import pytest

from src.eval import evaluate_test_lock as evaluation
from src.eval import test_run_guard as guard


@pytest.fixture
def isolated_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "LEDGER_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr(guard, "HISTORICAL_OUTPUTS", ())
    return guard.LEDGER_PATH


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch, isolated_guard):
    frame = pd.DataFrame({"split": ["test"] * 3, "topic": [0] * 3, "idx": [0, 1, 2],
                          "sent": ["fixture bad", "fixture neutral", "fixture good"], "sentiment": [0, 1, 2]})
    probabilities = np.array([[.7, .2, .1], [.2, .6, .2], [.1, .2, .7]])
    calls = []
    def load(**kwargs):
        calls.append("load_test")
        return frame.copy()
    monkeypatch.setattr(evaluation, "load_test_split_strict", load)
    monkeypatch.setattr(evaluation, "predict_phobert_probs", lambda **_: probabilities.copy())
    monkeypatch.setattr(evaluation, "evaluate_linear_baselines", lambda **_: {
        model: {"probs": probabilities.copy(), "model_id": "fixture:" + model, "source": "fixture"}
        for model in ("logreg", "linear_svm")})
    monkeypatch.setattr(evaluation, "_git_info", lambda: ("fixture", False))
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({model: {"tau_neutral": .51}
                                      for model in ("phobert_weighted", "logreg", "linear_svm")}))
    args = dict(confirm_test_lock=True, ckpt_dir=ckpt, thresholds_path=thresholds,
                out_metrics_json=tmp_path / "results/metrics.json", out_probs_npz=tmp_path / "results/probs.npz",
                out_t32_dir=tmp_path / "results/t32")
    return args, calls


def test_success_consumes_once_and_preserves_frozen_outputs(synthetic_run, isolated_guard):
    args, calls = synthetic_run
    report = evaluation.run_locked_test_evaluation(**args)
    assert set(report["linear_baselines"]) == {"logreg", "linear_svm"}
    ledger = json.loads(isolated_guard.read_text())
    assert ledger["status"] == "completed"
    assert ledger["result"]["evaluation_id"] == report["evaluation_id"]
    files = [args["out_metrics_json"], args["out_probs_npz"], *args["out_t32_dir"].iterdir()]
    before = {path: path.read_bytes() for path in files}
    with pytest.raises(guard.TestLockError, match="consumed"):
        evaluation.run_locked_test_evaluation(**args)
    assert calls == ["load_test"]
    assert before == {path: path.read_bytes() for path in files}


def test_changing_threshold_output_or_cwd_cannot_reset_consumption(synthetic_run, isolated_guard, tmp_path, monkeypatch):
    args, calls = synthetic_run
    evaluation.run_locked_test_evaluation(**args)
    args["thresholds_path"].write_text(json.dumps({"tau_neutral": .2}))
    args.update(out_metrics_json=tmp_path / "another.json", out_probs_npz=tmp_path / "another.npz", out_t32_dir=tmp_path / "another")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(guard.TestLockError, match="consumed"):
        evaluation.run_locked_test_evaluation(**args)
    assert calls == ["load_test"]
    assert not args["out_metrics_json"].exists()


def test_unconfirmed_run_does_not_consume_or_read_test(synthetic_run, isolated_guard):
    args, calls = synthetic_run
    args["confirm_test_lock"] = False
    with pytest.raises(guard.TestLockError, match="confirm-test-lock"):
        evaluation.run_locked_test_evaluation(**args)
    assert not isolated_guard.exists()
    assert not calls


def test_failure_after_reservation_stays_consumed(synthetic_run, isolated_guard, monkeypatch):
    args, calls = synthetic_run
    def fail(**kwargs):
        raise RuntimeError("fixture inference failure after labels were exposed")
    monkeypatch.setattr(evaluation, "predict_phobert_probs", fail)
    with pytest.raises(RuntimeError, match="fixture"):
        evaluation.run_locked_test_evaluation(**args)
    assert json.loads(isolated_guard.read_text())["status"] == "failed"
    with pytest.raises(guard.TestLockError):
        evaluation.run_locked_test_evaluation(**args)
    assert calls == ["load_test"]


@pytest.mark.parametrize("content", ["", "corrupt JSON", '{"status":"started"}', '{"status":"failed"}'])
def test_partial_interrupted_or_corrupt_ledger_blocks_before_read(synthetic_run, isolated_guard, content):
    args, calls = synthetic_run
    isolated_guard.write_text(content)
    with pytest.raises(guard.TestLockError):
        evaluation.run_locked_test_evaluation(**args)
    assert not calls
    assert isolated_guard.read_text() == content


def test_existing_artifact_blocks_even_if_ledger_was_removed(synthetic_run, isolated_guard, monkeypatch, tmp_path):
    args, calls = synthetic_run
    historical = tmp_path / "historical.json"
    historical.write_text("frozen historical report")
    monkeypatch.setattr(guard, "HISTORICAL_OUTPUTS", (historical,))
    with pytest.raises(guard.TestLockError, match="Existing frozen"):
        evaluation.run_locked_test_evaluation(**args)
    assert not isolated_guard.exists()
    assert not calls
    assert historical.read_text() == "frozen historical report"


def test_output_collision_blocks_before_read(synthetic_run, isolated_guard):
    args, calls = synthetic_run
    args["out_metrics_json"].parent.mkdir()
    args["out_metrics_json"].write_text("keep me")
    with pytest.raises(guard.TestLockError, match="Existing frozen"):
        evaluation.run_locked_test_evaluation(**args)
    assert not calls
    assert args["out_metrics_json"].read_text() == "keep me"


def test_concurrent_claims_have_one_winner(isolated_guard):
    barrier = Barrier(2)
    def claim():
        barrier.wait()
        try:
            with guard.reserve_test_run(confirm_test_lock=True, run_spec={}, output_paths=[]):
                return "won"
        except guard.TestLockError:
            return "blocked"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: claim(), range(2)))
    assert sorted(results) == ["blocked", "won"]
    assert json.loads(isolated_guard.read_text())["status"] == "completed"


def test_completed_ledger_survives_process_restart(isolated_guard):
    code = """from pathlib import Path
from src.eval import test_run_guard as guard
import sys
guard.LEDGER_PATH = Path(sys.argv[1])
guard.HISTORICAL_OUTPUTS = ()
try:
    with guard.reserve_test_run(confirm_test_lock=True, run_spec={}, output_paths=[]):
        pass
except guard.TestLockError:
    sys.exit(17)
"""
    first = subprocess.run([sys.executable, "-c", code, str(isolated_guard)], capture_output=True)
    second = subprocess.run([sys.executable, "-c", code, str(isolated_guard)], capture_output=True)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 17, second.stderr


def test_committed_historical_seal_blocks_official_evaluator(monkeypatch):
    ledger_path = guard.LEDGER_PATH
    before = ledger_path.read_bytes()
    receipt = json.loads(before)
    assert receipt["status"] == "completed"
    for name, digest in receipt["result"]["artifact_sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    def forbidden(**kwargs):
        pytest.fail("Official test rows must not be read again")
    monkeypatch.setattr(evaluation, "load_test_split_strict", forbidden)
    with pytest.raises(guard.TestLockError):
        evaluation.run_locked_test_evaluation(confirm_test_lock=True, ckpt_dir=Path("absent"))
    assert ledger_path.read_bytes() == before


def test_receipt_publication_failure_preserves_started_lock(isolated_guard, monkeypatch):
    def fail(*args):
        raise OSError("fixture disk failure")
    monkeypatch.setattr(guard, "_publish_receipt", fail)
    with pytest.raises(OSError, match="disk failure"):
        with guard.reserve_test_run(confirm_test_lock=True, run_spec={}, output_paths=[]):
            pass
    assert json.loads(isolated_guard.read_text())["status"] == "started"
    with pytest.raises(guard.TestLockError):
        with guard.reserve_test_run(confirm_test_lock=True, run_spec={}, output_paths=[]):
            pytest.fail("No retry after receipt publication failure")


def test_incomplete_model_set_cannot_publish_success(synthetic_run, isolated_guard, monkeypatch):
    args, _ = synthetic_run
    monkeypatch.setattr(evaluation, "evaluate_linear_baselines", lambda **_: {})
    with pytest.raises(ValueError, match="all three"):
        evaluation.run_locked_test_evaluation(**args)
    assert not args["out_metrics_json"].exists()
    assert json.loads(isolated_guard.read_text())["status"] == "failed"


def test_windows_directory_sync_does_not_open_directory(monkeypatch, tmp_path):
    from types import SimpleNamespace
    def forbidden(*args):
        pytest.fail("Windows cannot open a directory with os.O_RDONLY")
    monkeypatch.setattr(guard, "os", SimpleNamespace(name="nt", open=forbidden, fsync=forbidden))
    guard._sync_directory(tmp_path)


def test_posix_directory_sync_closes_descriptor_on_failure(monkeypatch, tmp_path):
    from types import SimpleNamespace
    closed = []
    def fail(descriptor):
        raise OSError("fixture sync failure")
    monkeypatch.setattr(guard, "os", SimpleNamespace(name="posix", O_RDONLY=0,
        open=lambda *_: 17, fsync=fail, close=closed.append))
    with pytest.raises(OSError, match="sync failure"):
        guard._sync_directory(tmp_path)
    assert closed == [17]

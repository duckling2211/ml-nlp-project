"""Durable one-shot reservation for the official final test evaluation.

The ledger is repository-scoped, independent of output paths and working
directory. A failed or interrupted run remains consumed because labels may
already have been exposed. There is deliberately no reset/force CLI option.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / "artifacts/eval/test_evaluation_ledger.json"
HISTORICAL_OUTPUTS = tuple(ROOT / name for name in (
    "artifacts/eval/test_locked_metrics.json",
    "artifacts/predictions/test_locked_probs.npz",
    "artifacts/predictions/locked_test_preds.npz",
    "artifacts/predictions/locked_test_preds.meta.json",
    "artifacts/predictions/locked_test_snapshot.json",
))


class TestLockError(RuntimeError):
    """The official final test run is unconfirmed or already consumed."""

    __test__ = False


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _sync_directory(path):
    if os.name == "nt":
        # Windows raises PermissionError when opening a directory with os.O_RDONLY.
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_receipt(path, receipt):
    # Atomic replacement retains an intact 'started' record if interrupted.
    with path.open(encoding="utf-8") as handle:
        current = json.load(handle)
    if current.get("reservation_id") != receipt["reservation_id"]:
        raise TestLockError("Test evaluation ledger ownership changed; manual audit required")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(receipt, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def reserve_test_run(*, confirm_test_lock, run_spec, output_paths):
    """Reserve before reading test rows. Existing, failed and corrupt ledgers all block."""
    if not confirm_test_lock:
        raise TestLockError("Refusing final test evaluation without --confirm-test-lock")
    path = LEDGER_PATH
    if path.exists():
        raise TestLockError(f"Final test evaluation already consumed or reserved: {path}")
    # Migration safeguard: deleting the ledger or choosing another output path
    # cannot make existing official results eligible for a new evaluation.
    existing = next((p for p in (*HISTORICAL_OUTPUTS, *map(Path, output_paths)) if p.exists()), None)
    if existing is not None:
        raise TestLockError(f"Existing frozen test artifact prevents evaluation: {existing}; audit/preserve the historical ledger")
    receipt = {"schema_version": 1, "reservation_id": uuid4().hex,
               "status": "started", "started_at_utc": _timestamp(), "run_spec": run_spec}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _sync_directory(path.parent)
    except FileExistsError as exc:
        raise TestLockError(f"Final test evaluation already consumed or reserved: {path}") from exc
    try:
        yield receipt
    except BaseException as exc:
        receipt.update(status="failed", finished_at_utc=_timestamp(), failure_type=type(exc).__name__)
        _publish_receipt(path, receipt)
        raise
    else:
        receipt.update(status="completed", finished_at_utc=_timestamp())
        _publish_receipt(path, receipt)

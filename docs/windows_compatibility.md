# Windows compatibility and CI

The pytest workflow runs the full suite on Ubuntu and Windows with Python 3.12 and Node 24. Matrix failures are independent (`fail-fast: false`). CPU Torch is installed before project dependencies; model downloads remain disabled during tests.

Before checkout, CI disables Git CRLF conversion so raw-source and frozen-artifact SHA-256 values retain their original bytes on Windows. For a new local checkout, use `git -c core.autocrlf=false clone <repository-url>`; do not regenerate manifests to accept converted source bytes.

Both runners use Python UTF-8 mode (`PYTHONUTF8=1`) for the Vietnamese project and its synthetic fixtures. For an equivalent local Windows run, set `$env:PYTHONUTF8="1"` before `python -m pytest -q` in PowerShell. Production JSON/HTML readers changed by this fix also specify UTF-8 explicitly.

Directory fsync is skipped on Windows, where opening directory handles via `os.open(..., os.O_RDONLY)` is unsupported. Ledger file flush/fsync, exclusive creation, atomic receipt replacement and repeat-run blocking remain enabled. Tests exercise native ledger lifecycle on each runner; focused regressions also verify the Windows directory-sync branch and descriptor cleanup when POSIX fsync fails.

Local macOS tests do not substitute for a successful Windows CI job. Check both matrix results on the final PR head before merge.

"""Launcher that tees stdout/stderr and full tracebacks to fp_model/benchmark.log."""
import os
import sys
import traceback
from pathlib import Path

# Ensure conda DLLs (BLAS/LAPACK) are discoverable before numpy/scipy load
if sys.platform == "win32":
    _prefix = Path(sys.prefix)
    for _sub in (
        _prefix / "Library" / "bin",
        _prefix / "Library" / "mingw-w64" / "bin",
        _prefix / "DLLs",
        _prefix,
    ):
        if _sub.is_dir():
            os.environ["PATH"] = str(_sub) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(_sub))

LOG_PATH = Path(__file__).resolve().parent / "benchmark.log"
ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def main() -> int:
    with LOG_PATH.open("w", encoding="utf-8") as logf:
        tee = _Tee(sys.stdout, logf)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = tee
        sys.stderr = tee
        try:
            from fp_model.run_benchmarks import run_all
            run_all()
            return 0
        except BaseException:
            traceback.print_exc()
            return 1
        finally:
            sys.stdout, sys.stderr = old_out, old_err


if __name__ == "__main__":
    raise SystemExit(main())

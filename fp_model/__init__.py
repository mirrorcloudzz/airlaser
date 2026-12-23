"""
Rigorous Fokker-Planck quantum-state evolution package for N2+ air lasing.
"""

import os
import sys
from pathlib import Path

# Ensure conda environment DLL directories (BLAS/LAPACK/MKL) are discoverable
# when python.exe is invoked directly without `conda activate`.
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

"""Locate bundled C++ headers and the on-disk cache for runtime-compiled solvers."""

import os
from pathlib import Path

PACKAGE = Path(__file__).parent
CACHE = Path(os.environ.get("SPECTRAL_RICCATI_CACHE", Path.home() / ".cache" / "spectral_riccati"))


def header_directory():
    # Installed wheels bundle include/sre inside the package, whereas editable builds read the repository root.
    installed = PACKAGE / "include"
    return installed if installed.exists() else PACKAGE.parents[1] / "include"

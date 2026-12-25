"""Filesystem layout and shared-library environment for the installed benchmark wheel."""

import importlib.util
import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
PAPER, BUILD = PACKAGE / "paper", PACKAGE / "build"
CACHE = Path(os.environ.get("SPECTRAL_RICCATI_CACHE", Path.home() / ".cache" / "spectral_riccati"))
CGPOPS = CACHE / "cgpops"


def library_directories():
    # Packaged baseline libraries link against CUDA and oneMKL shared libraries provided by NVIDIA and Intel wheels.
    nvidia = importlib.util.find_spec("nvidia")
    roots = nvidia.submodule_search_locations if nvidia else ()
    cuda = [path for root in roots for path in Path(root).glob("*/lib")]
    return [BUILD / "lib", BUILD / "ipopt" / "lib", *cuda, Path(sys.prefix) / "lib"]


def program_environment():
    known = os.environ.get("LD_LIBRARY_PATH")
    directories = [str(path) for path in library_directories()] + ([known] if known else [])
    return {**os.environ, "LD_LIBRARY_PATH": ":".join(directories), "CGPOPS_THIRD_PARTY": str(CGPOPS)}

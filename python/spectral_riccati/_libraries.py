"""Preload CUDA runtime, cuFFT, and NVRTC shared libraries from NVIDIA Python wheels when installed."""

import ctypes
import importlib.util
from pathlib import Path

LIBRARIES = ("libcudart.so.13", "libcufft.so.12", "libnvrtc.so.13")


def load():
    """Promote wheel-packaged CUDA libraries into the global symbol table before importing _gpu."""
    wheels = importlib.util.find_spec("nvidia")
    for name in LIBRARIES:
        for root in wheels.submodule_search_locations if wheels else ():
            for path in Path(root).glob(f"*/lib/{name}"):
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)

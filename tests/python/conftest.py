"""Parametrize device-agnostic tests across GPU and CPU backends, skipping GPU runs when no device is present."""

import ctypes
from importlib import import_module

import pytest


def has_gpu():
    try:
        runtime = import_module("spectral_riccati.gpu") and ctypes.CDLL("libcudart.so.13")
    except (ImportError, OSError):
        return False
    count = ctypes.c_int()
    return runtime.cudaGetDeviceCount(ctypes.byref(count)) == 0 and count.value > 0


@pytest.fixture(params=["gpu", "cpu"])
def device(request):
    if request.param == "gpu" and not has_gpu():
        pytest.skip("no NVIDIA GPU")
    return request.param


@pytest.fixture
def gpu():
    if not has_gpu():
        pytest.skip("no NVIDIA GPU")
    return "gpu"

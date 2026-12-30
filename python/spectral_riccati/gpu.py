"""Runtime GPU kernel compilation and on-disk caching via NVRTC."""

import atexit
import sys
from functools import lru_cache

from . import _libraries
from ._files import CACHE, header_directory

_libraries.load()

try:
    from . import _gpu
except ImportError as error:
    raise ImportError('GPU execution requires the CUDA runtime wheels from pip install "spectral-riccati[gpu]". '
                      'Pass device="cpu" to run on the CPU.') from error


def make_solver(problem, sizes, options, settings, threads):
    require_superblocks_fit(problem.states, options)
    return _gpu.make_solver(compiled_kernels(*problem.source), sizes, options, settings)


def require_superblocks_fit(states, options):
    most = _gpu.largest_state(options)
    if states > most:
        raise ValueError(f"view_modes={options.view_modes} and lattice_real={options.lattice_real!r} support up to "
                         f"{most} states on the GPU, got {states}")


@lru_cache(maxsize=32)
def compiled_kernels(declaration, definition):
    return _gpu.ProblemKernels(declaration, definition, [str(header_directory())], str(CACHE), announce_compilation)


# ProblemKernels retains announce_compilation, creating a module reference cycle unless cleared explicitly on exit.
atexit.register(compiled_kernels.cache_clear)


@lru_cache(maxsize=None)
def announce_compilation():
    print(f"Compiling the solver for this GPU. Later runs load it from {CACHE}.", file=sys.stderr)

"""Runtime CPU solver compilation and on-disk caching via the system C++20 compiler."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

from . import _core
from ._files import CACHE, header_directory

COMPILERS = ("c++", "g++", "clang++")
# Directed upward rounding in the depth certificate requires -frounding-math so the compiler respects rounding modes.
FLAGS = ("-std=c++20", "-O3", "-DNDEBUG", "-march=native", "-fno-math-errno", "-frounding-math", "-fPIC", "-shared",
         "-fvisibility=hidden", "-w")
# Prevent GCC from lowering fixed small row copies into rep movsb or library calls.
GCC_FLAGS = ("-fno-tree-loop-distribute-patterns",)
CHAIN_STEPS = ("ResolventStep", "RiccatiKalmanStep")
REALS = ("double", "float")


def make_solver(problem, sizes, options, settings, threads):
    require_vector_units()
    return _core.load_cpu_solver(str(compiled_library(program(problem, options))), sizes, options, settings, threads)


def program(problem, options):
    """Emit the translation unit exporting one problem's specialized CpuNewtonSqp instantiation."""
    if options.chain_step not in CHAIN_STEPS:
        raise ValueError(f"chain_step must be one of {', '.join(CHAIN_STEPS)}, got {options.chain_step!r}")
    if options.lattice_real not in REALS or options.krylov_real not in REALS:
        raise ValueError(f"CPU lattice_real and krylov_real must be 'double' or 'float', got "
                         f"{options.lattice_real!r} and {options.krylov_real!r}")
    declaration, definition = problem.source
    return (f'#include "sre/cpu/program/solver_program.hpp"\n{declaration}{definition}\n'
            f"SRE_EXPORT_CPU_SOLVER(sre::Problem, {options.view_modes}, {options.view_depth}, "
            f"sre::{options.chain_step}, {options.lattice_real}, {options.krylov_real})\n")


@lru_cache(maxsize=None)
def compiled_library(source):
    library = CACHE / "cpu" / f"{fingerprint(source)}.so"
    if not library.exists():
        announce_compilation()
        library.parent.mkdir(parents=True, exist_ok=True)
        compile_library(source, library)
    return library


def fingerprint(source):
    """Hash generated source, headers, compiler flags, and host CPU model and ISA flags under -march=native."""
    parts = [source, *flags(), compiler_version(), processor()["model name"], processor()["flags"]]
    parts += [header.read_text() for header in sorted(header_directory().rglob("sre/**/*.[hc]*"))]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:32]


def compile_library(source, library):
    # Build inside a sibling temporary directory and publish atomically via os.replace for multi-process safety.
    with tempfile.TemporaryDirectory(dir=library.parent) as directory:
        unit, built = Path(directory, "solver.cpp"), Path(directory, "solver.so")
        unit.write_text(source)
        command = [compiler(), *flags(), f"-I{header_directory()}", str(unit), "-lpthread", "-lm", "-o", str(built)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{compiler()} could not compile the solver:\n{result.stderr}")
        os.replace(built, library)


@lru_cache(maxsize=None)
def compiler():
    chosen = os.environ.get("CXX")
    found = shutil.which(chosen) if chosen else next(filter(None, map(shutil.which, COMPILERS)), None)
    if found is None:
        raise RuntimeError(f"no C++20 compiler ({chosen or 'c++, g++, clang++'}) found on PATH. "
                           "Install g++ or clang++, or set CXX.")
    return found


@lru_cache(maxsize=None)
def compiler_version():
    return subprocess.run([compiler(), "--version"], capture_output=True, text=True, check=True).stdout


def flags():
    return FLAGS if "clang" in compiler_version() else FLAGS + GCC_FLAGS


@lru_cache(maxsize=None)
def processor():
    first, _, _ = Path("/proc/cpuinfo").read_text().partition("\n\n")
    return {name.strip(): value.strip() for name, _, value in (line.partition(":") for line in first.splitlines())}


def require_vector_units():
    missing = {"avx2", "fma"} - set(processor().get("flags", "").split())
    if missing:
        raise RuntimeError(f"CPU execution requires an x86-64 processor with AVX2 and FMA (missing "
                           f"{', '.join(sorted(missing))})")


@lru_cache(maxsize=None)
def announce_compilation():
    print(f"Compiling the solver for this CPU. Later runs load it from {CACHE}.", file=sys.stderr)

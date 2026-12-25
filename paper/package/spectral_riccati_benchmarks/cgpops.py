"""Local compilation helper for building the proprietary CGPOPS baseline against a user-supplied release."""

import os
from pathlib import Path
import shutil
import subprocess

from .locations import BUILD, CGPOPS, PAPER, program_environment

SCRIPTS = PAPER / "orbit" / "cgpops" / "scripts"


def build(release=None):
    """Verify a CGPOPS release against the paper's SHA-256 checksums, apply the global-degree patch, and build."""
    if release is None:
        raise SystemExit("usage: python -m spectral_riccati_benchmarks cgpops /path/to/CGPOPS-Release-2026")
    release = Path(release).expanduser().resolve()
    environment = {**program_environment(), "CGPOPS_DIR": str(release)}
    subprocess.run([SCRIPTS / "prepare_cgpops.sh"], check=True, env=environment)
    compiled = CGPOPS / "compiled"
    subprocess.run(["cmake", "-S", SCRIPTS.parent, "-B", compiled, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DCGPOPS_DIR={release}", f"-DCGPOPS_GLOBAL_DIR={CGPOPS / 'cgpops'}",
                    f"-DIPOPT_PREFIX={BUILD / 'ipopt'}"], check=True, env=environment)
    subprocess.run(["cmake", "--build", compiled, "-j", str(max(1, (os.cpu_count() or 2) // 2))], check=True,
                   env=environment)
    programs = CGPOPS / "build" / "paper" / "orbit" / "cgpops"
    programs.mkdir(parents=True, exist_ok=True)
    for name in ("solve_orbit_cgpops_stock", "solve_orbit_cgpops_global"):
        shutil.copy2(compiled / name, programs / name)
    print("CGPOPS is ready: python -m spectral_riccati_benchmarks table1 --solvers cgpops")


def build_tree():
    """Return a unified build directory linking the packaged binaries alongside locally compiled CGPOPS targets."""
    built = CGPOPS / "build"
    if not (built / "paper" / "orbit" / "cgpops").exists():
        return BUILD
    for path in ("applications", "paper/orbit/birkhoff", "paper/orbit/reference", "paper/quadrotor"):
        link = built / path
        if link.is_symlink():
            if link.readlink() == BUILD / path:
                continue
            link.unlink()
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(BUILD / path)
    return built

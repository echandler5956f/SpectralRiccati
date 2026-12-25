"""Command-line entry point for reproducing Section VIII benchmarks, tables, and figures."""

import argparse
import os
import runpy
import sys

from . import cgpops
from .locations import BUILD, PAPER, program_environment

LIVE = {"table1": "orbit/reproduce_table1.py", "table2": "quadrotor/reproduce_table2.py"}
PROGRAMS = {"solve_orbit": "applications/solve_orbit", "birkhoff": "paper/orbit/birkhoff/solve_orbit_transfer",
            "shoot_orbit": "paper/orbit/reference/shoot_orbit", "fly_sre": "paper/quadrotor/sre/fly_sre",
            "fly_acados": "paper/quadrotor/acados/fly_acados",
            "fly_crocoddyl": "paper/quadrotor/crocoddyl/fly_crocoddyl"}
RECORDED = {"recorded-table1": "table1_orbit.py", "recorded-table2": "table2_quadrotor.py",
            "figure1": "fig1_kkt_structure.py", "figure2": "fig2_gain_portraits.py",
            "figure3": "fig3_orbit_scaling.py", "figure4": "fig4_quadrotor_pareto.py"}

SUMMARY = f"""commands:
  table1, table2      repeat the solves and flights of Tables I and II beside their records
  {', '.join(PROGRAMS)}
                      run one benchmark program with its own arguments
  cgpops RELEASE      build the CGPOPS baseline from your licensed copy, for table1 --solvers cgpops
  {', '.join(RECORDED)}
                      print a table or draw a figure from the archived runs"""


def run_script(path, arguments):
    sys.argv = [str(path), *arguments]
    sys.path.insert(0, str(path.parent))
    runpy.run_path(str(path), run_name="__main__")


def main():
    parser = argparse.ArgumentParser(prog="python -m spectral_riccati_benchmarks", epilog=SUMMARY,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, usage="%(prog)s command ...")
    parser.add_argument("command", choices=[*LIVE, *PROGRAMS, "cgpops", *RECORDED], metavar="command")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    options = parser.parse_args(sys.argv[1:] or ["--help"])
    os.environ.update(program_environment())
    if options.command in LIVE:
        run_script(PAPER / LIVE[options.command], [str(cgpops.build_tree()), *options.arguments])
    elif options.command in RECORDED:
        run_script(PAPER / "figures" / RECORDED[options.command], options.arguments or [os.getcwd()])
    elif options.command == "cgpops":
        cgpops.build(*options.arguments)
    else:
        program = BUILD / PROGRAMS[options.command]
        os.execve(program, [str(program), *options.arguments], os.environ)


if __name__ == "__main__":
    main()

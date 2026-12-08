"""
Core EoS modeling pipeline: energy density and pressure for a parameter set,
used downstream for neutron-star structure (TOV) calculations.
"""

import time

import numpy as np

import rmf_solver as rmf
import training_data as td


def evaluate_eos(ps, n=td.N_GRID):
    """Energy density and pressure (MeV/fm^3) from the exact solver."""
    eos = rmf.compute_eos(ps, n)
    return (eos["energy_density"], eos["pressure"]), "exact"


if __name__ == "__main__":
    # regression cases: two published sets and a stiffer NL3 variant
    for name, scale in [("GM1", 1.0), ("TM1", 1.0), ("NL3", 1.3)]:
        ps = rmf.load_parameter_set(name)
        ps["Cs"] *= scale
        t0 = time.perf_counter()
        (eps, P), source = evaluate_eos(ps)
        dt = time.perf_counter() - t0
        exact = rmf.compute_eos(ps, td.N_GRID)["pressure"]
        err = np.max(np.abs(P / exact - 1))
        print(f"{name} x{scale}: {source:26s} {dt * 1e3:6.1f} ms   max error {err:.1e}")

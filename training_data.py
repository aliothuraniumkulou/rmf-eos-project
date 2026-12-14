"""
Training data for the EoS surrogate: exact-solver curves for random parameter sets.
All numbers (density grid, number of sets, spread, tolerances) are in surrogate_settings.json.

Usage:
    python training_data.py
"""

import json

import numpy as np

import rmf_solver as rmf

S = json.load(open("surrogate_settings.json"))
N_GRID = np.geomspace(S["density_min_fm3"], S["density_max_fm3"], S["density_points"])


def check_causality(eps,P):
    cs2=np.gradient(P,axis=-1)/np.gradient(eps,axis=-1)
    return (cs2>=0)&(cs2<=1)


def check_thermo(n,eps,P):
    slope=np.gradient(eps,n,axis=-1,edge_order=2)
    err=np.abs(n*slope-eps-P)/(eps+P)
    return err<S["thermo_tolerance"]


def exact_curves(param_sets, n=N_GRID):
    """Couplings X, energy density EPS, pressure P (MeV/fm^3) and base set name for each parameter set."""
    X, EPS, P, base = [], [], [], []
    for ps in param_sets:
        eos = rmf.compute_eos(ps, n)
        if np.all(eos["pressure"] > 0):   # skip sets with negative pressure
            X.append([ps[k] for k in rmf.PARAM_KEYS])
            EPS.append(eos["energy_density"])
            P.append(eos["pressure"])
            base.append(ps["name"])
    return np.array(X), np.array(EPS), np.array(P), np.array(base)


if __name__ == "__main__":
    sets = rmf.sample_parameter_sets(S["n_training_sets"], spread=S["parameter_spread"])
    X, EPS, P, base = exact_curves(sets)
    np.savez("training_data.npz", X=X, EPS=EPS, P=P, n=N_GRID, base=base)
    print(f"{len(X)} parameter sets saved to training_data.npz")

"""
Surrogate workflow helpers: load training data, fit the surrogate, benchmark it,
and export the checkpoint together with a stress-test audit summary (JSON).
All thresholds come from surrogate_settings.json.
"""

import json
import timeit

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import rmf_solver as rmf
import training_data as td

S = json.load(open("surrogate_settings.json"))
N0 = 0.16   # nuclear saturation density, fm^-3


def load_training(path="training_data.npz"):
    """Couplings X, log-curves Y = [log eps, log P], exact pressure P, density grid n, base set names."""
    d = np.load(path)
    Y = np.log(np.hstack([d["EPS"], d["P"]]))   # logs: positive, and smooth across many decades
    return d["X"], Y, d["P"], d["n"], d["base"]


def train(X, Y, degree):
    """Scaled polynomial regression from couplings to whole log-curves."""
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree), LinearRegression()).fit(X, Y)


def predict(model, X):
    """Energy density and pressure curves (MeV/fm^3), one row per parameter set."""
    return np.split(np.exp(model.predict(X)), 2, axis=1)


def benchmark(model, X):
    """Per-set time of the exact solver (new sets) and of the surrogate (batch of all X)."""
    sets = rmf.sample_parameter_sets(S["benchmark_sets"], spread=S["parameter_spread"], seed=S["benchmark_seed"])
    t_exact = timeit.timeit(lambda: td.exact_curves(sets), number=1) / len(sets)
    t_sur = timeit.timeit(lambda: model.predict(X), number=10) / (10 * len(X))
    speed = {"exact_ms_per_set": round(t_exact * 1e3, 2), "surrogate_us_per_set": round(t_sur * 1e6, 2),
             "speedup": round(t_exact / t_sur)}
    print(f"exact {speed['exact_ms_per_set']} ms per set, surrogate {speed['surrogate_us_per_set']} us per set, "
          f"speedup x{speed['speedup']:,}")
    return speed


def _stats(err, ok, fallback):
    return {"max_rel_error": round(float(err.max()), 5), "median_rel_error": round(float(np.median(err)), 6),
            "physics_pass_rate": round(float(ok.mean()), 4), "fallback_point_rate": round(float(fallback.mean()), 4)}


def export(model, X, n, err, physics_ok, flagged, base, speed, path="stress_test_audit.json"):
    """Save the checkpoint and the stress-test audit (JSON), plot error vs density, download both files."""
    fallback = (err > S["max_rel_error"]) | ~physics_ok
    regimes = {"low (below 1 n0)": n < N0, "mid (1 to 3 n0)": (n >= N0) & (n < 3 * N0), "high (3 to 8 n0)": n >= 3 * N0}
    audit = {
        "description": "Stress test of the polynomial EoS surrogate on held-out couplings, with fallback audit",
        "held_out_sets": int(len(err)),
        "thresholds": {"max_rel_error": S["max_rel_error"], "thermo_tolerance": S["thermo_tolerance"],
                       "flag_rate": S["flag_rate"], "causality": "0 <= cs^2 <= 1"},
        "speed": speed,
        "overall": _stats(err, physics_ok, fallback),
        "by_density_regime": {k: _stats(err[:, m], physics_ok[:, m], fallback[:, m]) for k, m in regimes.items()},
        "by_parameter_family": {b: _stats(err[base == b], physics_ok[base == b], fallback[base == b])
                                for b in sorted(set(base))},
        "flagged_densities_fm3": [round(float(x), 4) for x in n[flagged]],
    }
    json.dump(audit, open(path, "w"), indent=2)
    joblib.dump(dict(model=model, n=n, flagged=flagged, x_min=X.min(0), x_max=X.max(0)), "surrogate.joblib")

    import matplotlib.pyplot as plt
    plt.semilogy(n / N0, err.max(axis=0), label="worst held-out error")
    plt.axhline(S["max_rel_error"], color="red", linestyle="--", label="1% limit")
    plt.xlabel("density / n0"), plt.ylabel("relative pressure error"), plt.legend(), plt.show()

    try:
        from google.colab import files
        files.download("surrogate.joblib")
        files.download(path)
    except ImportError:
        print("saved surrogate.joblib and", path)

    import pandas as pd
    return pd.DataFrame(audit["by_density_regime"]).T


def load(path="surrogate.joblib"):
    return joblib.load(path)


def predict_one(sur, ps):
    """Surrogate curves for one parameter set, with the flagged densities replaced by exact values.
    Also returns whether the couplings are inside the training range."""
    x = np.array([[ps[k] for k in rmf.PARAM_KEYS]])
    in_range = bool(np.all(x >= sur["x_min"]) and np.all(x <= sur["x_max"]))
    eps, P = (a[0] for a in predict(sur["model"], x))
    f = sur["flagged"]
    if in_range and f.any():
        exact = rmf.compute_eos(ps, sur["n"][f])
        eps[f], P[f] = exact["energy_density"], exact["pressure"]
    return eps, P, in_range

"""
Exact relativistic mean-field (RMF) equation of state.

Model: nonlinear sigma-omega-rho Walecka model with optional omega^4 term,
for cold, charge-neutral, beta-equilibrated neutron-star matter (n, p, e, mu).

Conventions (Glendenning form):
    m*      = m - x,           x = g_sigma * sigma
    U(x)    = x^2 / (2 Cs) + (b m / 3) x^3 + (c / 4) x^4
    w       = g_omega * omega_0,  solves  w / Cw + d w^3 = n_B
    r       = g_rho * rho_03 = Cr (n_p - n_n) / 2      (isospin +-1/2)
with Cs = (g_sigma/m_sigma)^2, Cw = (g_omega/m_omega)^2, Cr = (g_rho/m_rho)^2.

Units: internally fm^-1 for masses/energies and fm^-3 for densities.
Energy density and pressure are returned in MeV/fm^3.

Usage:
    python rmf_solver.py                  # parameter set from config.yaml
    python rmf_solver.py --set GM1
"""

import argparse
import csv
import os

import numpy as np
import yaml
from scipy.optimize import brentq

HBARC = 197.3269804          # MeV fm
M_E = 0.51099895 / HBARC     # electron mass, fm^-1
M_MU = 105.6583755 / HBARC   # muon mass, fm^-1
PI2 = np.pi ** 2


# ---------------------------------------------------------------------------
# Parameter handling
# ---------------------------------------------------------------------------

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_parameter_set(name, path="parameter_sets.csv"):
    """Read one row of the parameter table and convert to internal units."""
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["set"] == name:
                return {
                    "name": name,
                    "m": float(row["m_nucleon_MeV"]) / HBARC,
                    "Cs": float(row["Cs_fm2"]),
                    "Cw": float(row["Cw_fm2"]),
                    "Cr": float(row["Cr_fm2"]),
                    "b": float(row["b"]),
                    "c": float(row["c"]),
                    "d": float(row["d_omega"]),
                }
    raise KeyError(f"Parameter set '{name}' not found in {path}")


PARAM_KEYS = ["Cs", "Cw", "Cr", "b", "c", "d"]


def sample_parameter_sets(n, spread=0.10, seed=0, path="parameter_sets.csv"):
    """Random parameter sets within +-spread of NL3, GM1 and TM1 (sensitivity studies)."""
    rng = np.random.default_rng(seed)
    bases = [load_parameter_set(s, path) for s in ("NL3", "GM1", "TM1")]
    sets = []
    for i in range(n):
        ps = dict(bases[i % 3])
        for k in PARAM_KEYS:
            ps[k] *= 1 + rng.uniform(-spread, spread)
        sets.append(ps)
    return sets


# ---------------------------------------------------------------------------
# Free Fermi gas pieces (spin-1/2, degeneracy 2)
# ---------------------------------------------------------------------------

def fermi_gas(kf, m):
    """Return (scalar density, energy density, pressure) for one species."""
    if kf <= 0.0:
        return 0.0, 0.0, 0.0
    ef = np.sqrt(kf * kf + m * m)
    t = kf / m if m > 0 else np.inf
    L = np.arcsinh(t) if m > 0 else 0.0
    ns = m / (2 * PI2) * (kf * ef - m * m * L)
    eps = (kf * ef * (2 * kf * kf + m * m) - m ** 4 * L) / (8 * PI2)
    if t < 1e-2:
        # series form avoids cancellation just above a particle threshold
        p = m ** 4 / (3 * PI2) * (t ** 5 / 5 - t ** 7 / 14 + t ** 9 / 24)
    else:
        p = (kf * ef * (2 * kf * kf - 3 * m * m) + 3 * m ** 4 * L) / (24 * PI2)
    return ns, eps, p


def fermi_momentum(n):
    return (3 * PI2 * max(n, 0.0)) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------
# Mean fields
# ---------------------------------------------------------------------------

def solve_sigma(kfn, kfp, ps, xtol=1e-14):
    """Self-consistent scalar field x = g_sigma*sigma for given Fermi momenta."""
    m, Cs, b, c = ps["m"], ps["Cs"], ps["b"], ps["c"]

    def gap(x):
        ms = m - x
        ns = fermi_gas(kfn, ms)[0] + fermi_gas(kfp, ms)[0]
        return x / Cs + b * m * x ** 2 + c * x ** 3 - ns

    return brentq(gap, 0.0, m * (1 - 1e-10), xtol=xtol)


def solve_omega(nb, ps, xtol=1e-14):
    """Vector field w = g_omega*omega_0 from w/Cw + d w^3 = n_B."""
    Cw, d = ps["Cw"], ps["d"]
    if d == 0.0:
        return Cw * nb
    return brentq(lambda w: w / Cw + d * w ** 3 - nb, 0.0, Cw * nb, xtol=xtol)


# ---------------------------------------------------------------------------
# State at fixed baryon density and proton fraction
# ---------------------------------------------------------------------------

def nucleon_state(nb, yp, ps, xtol=1e-14, leptons=True):
    m, Cs, Cw, Cr, b, c, d = (ps[k] for k in ("m", "Cs", "Cw", "Cr", "b", "c", "d"))
    n_p, n_n = yp * nb, (1 - yp) * nb
    kfn, kfp = fermi_momentum(n_n), fermi_momentum(n_p)

    x = solve_sigma(kfn, kfp, ps, xtol)
    ms = m - x
    w = solve_omega(nb, ps, xtol)
    r = Cr * (n_p - n_n) / 2

    mu_n = np.sqrt(kfn ** 2 + ms ** 2) + w - r / 2
    mu_p = np.sqrt(kfp ** 2 + ms ** 2) + w + r / 2

    _, eps_n, p_n = fermi_gas(kfn, ms)
    _, eps_p, p_p = fermi_gas(kfp, ms)
    U = x ** 2 / (2 * Cs) + b * m * x ** 3 / 3 + c * x ** 4 / 4
    eps_w = w ** 2 / (2 * Cw) + 0.75 * d * w ** 4
    p_w = w ** 2 / (2 * Cw) + 0.25 * d * w ** 4
    e_r = r ** 2 / (2 * Cr)

    eps = eps_n + eps_p + U + eps_w + e_r
    p = p_n + p_p - U + p_w + e_r

    state = {"nb": nb, "yp": yp, "mstar": ms / m, "mu_n": mu_n, "mu_p": mu_p,
             "n_e": 0.0, "n_mu": 0.0, "eps": eps, "p": p}

    if leptons:
        mu_e = mu_n - mu_p
        kfe = np.sqrt(max(mu_e ** 2 - M_E ** 2, 0.0))
        kfmu = np.sqrt(max(mu_e ** 2 - M_MU ** 2, 0.0))
        _, eps_e, p_e = fermi_gas(kfe, M_E)
        _, eps_mu, p_mu = fermi_gas(kfmu, M_MU)
        state["n_e"] = kfe ** 3 / (3 * PI2)
        state["n_mu"] = kfmu ** 3 / (3 * PI2)
        state["eps"] += eps_e + eps_mu
        state["p"] += p_e + p_mu
    return state


# ---------------------------------------------------------------------------
# Beta-equilibrated neutron-star matter
# ---------------------------------------------------------------------------

def beta_equilibrium(nb, ps, xtol=1e-14):
    """Solve charge neutrality n_p = n_e + n_mu with mu_e = mu_n - mu_p."""
    def charge(yp):
        s = nucleon_state(nb, yp, ps, xtol)
        return (s["n_e"] + s["n_mu"] - yp * nb) / nb

    yp = brentq(charge, 1e-10, 0.5, xtol=xtol)
    s = nucleon_state(nb, yp, ps, xtol)
    return {
        "n_B": nb,
        "energy_density": s["eps"] * HBARC,   # MeV/fm^3
        "pressure": s["p"] * HBARC,           # MeV/fm^3
        "mu_B": s["mu_n"] * HBARC,            # MeV
        "proton_fraction": yp,
        "mstar_over_m": s["mstar"],
    }


def compute_eos(ps, n_grid, xtol=1e-14):
    """Exact EoS table on a baryon density grid (fm^-3)."""
    rows = [beta_equilibrium(nb, ps, xtol) for nb in n_grid]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


# ---------------------------------------------------------------------------
# Symmetric nuclear matter: saturation properties of a parameter set
# ---------------------------------------------------------------------------

def snm_energy_per_nucleon(nb, ps):
    s = nucleon_state(nb, 0.5, ps, leptons=False)
    return (s["eps"] / nb - ps["m"]) * HBARC


def saturation_properties(ps):
    """Saturation density, E/A, incompressibility K, m*/m and symmetry energy J."""
    n0 = brentq(lambda n: nucleon_state(n, 0.5, ps, leptons=False)["p"], 0.10, 0.20,
                xtol=1e-12)
    h = 1e-3 * n0
    e = [snm_energy_per_nucleon(n0 + k * h, ps) for k in (-1, 0, 1)]
    K = 9 * n0 ** 2 * (e[2] - 2 * e[1] + e[0]) / h ** 2
    s = nucleon_state(n0, 0.5, ps, leptons=False)
    kf = fermi_momentum(n0 / 2)
    ef = np.sqrt(kf ** 2 + (s["mstar"] * ps["m"]) ** 2)
    J = (kf ** 2 / (6 * ef) + ps["Cr"] * n0 / 8) * HBARC
    return {"n0": n0, "E/A": e[1], "K": K, "m*/m": s["mstar"], "J": J}


# ---------------------------------------------------------------------------
# Script entry point: one parameter set, one EoS table
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Exact RMF EoS solver")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", default=None, help="override parameter_set")
    args = parser.parse_args()

    cfg = load_config(args.config)
    name = args.set or cfg["parameter_set"]
    ps = load_parameter_set(name, cfg["parameter_file"])
    g = cfg["density_grid"]
    n_grid = np.linspace(g["n_min_fm3"], g["n_max_fm3"], g["n_points"])
    out_dir = cfg["output"]["directory"]
    os.makedirs(out_dir, exist_ok=True)

    sat = saturation_properties(ps)
    print(f"Parameter set {name}")
    print(f"  n0 = {sat['n0']:.4f} fm^-3   E/A = {sat['E/A']:.2f} MeV   "
          f"K = {sat['K']:.1f} MeV   m*/m = {sat['m*/m']:.3f}   J = {sat['J']:.1f} MeV")

    eos = compute_eos(ps, n_grid, cfg["solver"]["xtol"])

    out = os.path.join(out_dir, f"eos_{name}.csv")
    keys = list(eos)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        w.writerows(zip(*(eos[k] for k in keys)))

    print(f"\n{'n_B [fm^-3]':>12} {'eps [MeV/fm3]':>14} {'P [MeV/fm3]':>12} {'Y_p':>7}")
    for i in range(0, len(n_grid), max(1, len(n_grid) // 10)):
        print(f"{eos['n_B'][i]:12.4f} {eos['energy_density'][i]:14.3f} "
              f"{eos['pressure'][i]:12.3f} {eos['proton_fraction'][i]:7.4f}")
    print(f"\nWrote {len(n_grid)} rows to {out}")


if __name__ == "__main__":
    main()

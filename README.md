# RMF equation-of-state solver

Exact relativistic mean-field (RMF) equation of state for cold, charge-neutral,
beta-equilibrated neutron-star matter (neutrons, protons, electrons, muons).

## Files

| File | Purpose |
|---|---|
| `rmf_solver.py` | Exact solver: mean fields, beta equilibrium, EoS table, saturation properties, parameter sampling |
| `training_data.py` | Exact-solver energy density and pressure curves for random parameter sets (surrogate training data) |
| `surrogate_tools.py` | Surrogate workflow helpers: load data, fit, benchmark, export checkpoint and stress-test audit |
| `surrogate_settings.json` | Every surrogate number (grid, sets, spread, tolerances, thresholds) with the reason for each |
| `eos_pipeline.py` | Core EoS pipeline used downstream (TOV); `evaluate_eos()` plus regression cases |
| `parameter_sets.csv` | Published parameter sets (NL3, GM1, TM1) in one common convention |
| `config.yaml` | Parameter set, density grid, solver tolerance, output folder |
| `requirements.txt` | Python dependencies |
| `notebooks/eos_surrogate_training.ipynb` | Colab notebook for the surrogate model |

## Run

```bash
pip install -r requirements.txt
python rmf_solver.py            # set from config.yaml
python rmf_solver.py --set TM1
python training_data.py        # random parameter sets, settings from surrogate_settings.json
```

Output: `output/eos_<SET>.csv` with columns `n_B` (fm^-3), `energy_density` and
`pressure` (MeV/fm^3), `mu_B` (MeV), `proton_fraction`, `mstar_over_m`.

## Model

Nonlinear sigma-omega-rho model with an optional omega^4 term (TM1), in Glendenning's form:

- m* = m − x, with x = g_σ σ, from x/Cs + b m x² + c x³ = n_s
- w = g_ω ω₀, from w/Cw + d w³ = n_B
- ρ coupling to isospin ±1/2: r = Cr (n_p − n_n)/2

Cs = (g_σ/m_σ)², Cw = (g_ω/m_ω)², Cr = (g_ρ/m_ρ)² in fm². NL3 and TM1 were
converted from their published couplings: the ρ coupling is doubled for the
isospin-1/2 convention, b = −g₂/(m g_σ³), c = g₃/g_σ⁴ and d = c₃/g_ω⁴.

Saturation properties reproduced by `saturation_properties()`:

| Set | n₀ (fm⁻³) | E/A (MeV) | K (MeV) | m*/m | J (MeV) |
|---|---|---|---|---|---|
| NL3 | 0.148 | −16.24 | 271.5 | 0.595 | 37.4 |
| GM1 | 0.153 | −16.30 | 300.0 | 0.700 | 32.5 |
| TM1 | 0.145 | −16.26 | 281.2 | 0.634 | 36.9 |

## References

- NL3: G. A. Lalazissis, J. König, P. Ring, Phys. Rev. C 55, 540 (1997)
- GM1: N. K. Glendenning, S. A. Moszkowski, Phys. Rev. Lett. 67, 2414 (1991)
- TM1: Y. Sugahara, H. Toki, Nucl. Phys. A 579, 557 (1994)

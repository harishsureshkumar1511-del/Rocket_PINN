# Rocket_PINN Experiment & Development Log

## 2026-12-10 — Project Initialization (Gate 0 & Gate 1)
- **Target:** Parabolic Bell (Rao) Nozzle ($M_e \approx 3\text{--}5+$) parameterized for gradient-based shape optimization.
- **Structure:** Adopted modular layout (`config/`, `src/`, `tests/`, `artifacts/`) inspired by `MGT_PINN`.
- **Completed:** Differentiable Rao Bell contour (`src/physics/geometry.py`), 2D axisymmetric Euler (`src/physics/euler.py`), variable-$\gamma(T)$ Navier-Stokes (`src/physics/navier_stokes.py`), and `11/11` `pytest` suite (`tests/test_geometry_and_physics.py`).

## 2026-12-11 — `6×256` Training, `bl_feat=0.03` Retrain & Multi-Altitude Optimization
- **Inviscid Euler (`artifacts/euler_pinn_v2.pt`, `in_dim=8`, `6×256`):**
  - Polished (`800` Adam + `120` L-BFGS, `44m 21s`): `l2_u = 3.46%`, `mdot_rel_err = 6.03%`, `p_exit_rel_err = 8.88%`, `cf_vac_rel_err = 11.86%`, `l2_p = 18.05%`, `l2_rho = 21.56%`.
  - Recommended as primary surrogate for quantitative thrust/$I_{sp}$ sweeps and shape optimization.
- **Viscous Navier-Stokes (`artifacts/ns_pinn_v2.pt`, `in_dim=9`, `6×256`, `bl_feat=0.03`):**
  - Retrained (`800` Adam + `80` L-BFGS, `1h 17m`): `l2_u = 6.22%`, `l2_p = 14.84%`, `l2_rho = 17.14%`, `p_exit_rel_err = 28.89%` (down from `38.43%`), `mdot_rel_err = 14.14%`.
  - Recommended for qualitative viscous boundary-layer, adiabatic wall temperature, and shear trends.
- **Multi-Altitude Rao Bell Optimizations (`r_t=0.042 m`, `mass_weight=0.02`):**
  - Euler Vacuum (`0 Pa`, `artifacts/optimized_rao_bell.json`): `eps=28.51`, `theta_n=39.95°`, `theta_e=5.46°`, `lf=0.764`, `Rc=1.988`, `F=44,476.4 N`, `Isp=289.85 s`, `M_e=3.99`.
  - Euler 12 km (`18,340 Pa`, `artifacts/optimized_rao_bell_18340pa.json`): `eps=21.53`, `F=48,731.7 N`, `Isp=272.73 s`, `M_e=3.70`.
  - Euler Sea-Level (`101,325 Pa`, `artifacts/optimized_rao_bell_sea_level_101325pa.json`): `eps=2.55`, `F=36,551.5 N`, `Isp=243.97 s`, `M_e=2.92`.
  - NS Vacuum (`0 Pa`, `artifacts/optimized_rao_bell_ns.json`): `eps=27.82`, `F=31,747.5 N`, `Isp=218.21 s`, `M_e=2.97`.

## 2026-12-13 — CLI Safety, Literature Benchmark & Repo Handoff
- Fixed `scripts/run_pipeline.py --mode optimize` to write solver/altitude-tagged JSONs by default (or `--out <path>`).
- Added `scripts/benchmark_literature.py` to evaluate `euler_pinn_v2.pt` and `ns_pinn_v2.pt` against `data/literature_benchmarks.csv`.
- Added `README.md`, `requirements.txt`, `.gitignore`, and initialized Git repository.

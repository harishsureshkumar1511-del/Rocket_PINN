# Rocket_PINN Taskflow & Validation Checklist

## Completed
- [x] **Gate 0:** Project scaffolding (`config/`, `src/`, `tests/`, `artifacts/`, `happening.md`, `TASKFLOW.md`)
- [x] **Gate 1:** Differentiable Rao Parabolic Bell geometry (`src/physics/geometry.py`: circular throat arc + quadratic Bezier) + 2D axisymmetric Euler (`src/physics/euler.py`) + unit tests (`tests/test_geometry_and_physics.py`)
- [x] **Data Audit:** Dual-check CSV credibility & physics audit (`scripts/audit_rocket_csvs.py`) + literature cross-check (`data/literature_benchmarks.csv`)
- [x] **Physics Upgrades:** Thermodynamically consistent `cp(T)`, `gamma(T)`, `enthalpy_of_T` & Sutherland viscosity (`src/physics/gas_properties.py`), 2D axisymmetric Navier-Stokes + wall-distance mixing-length eddy viscosity + adaptive artificial viscosity (`src/physics/navier_stokes.py`), corrected Sauer 2D transonic throat profile (`src/training/trainer.py`)
- [x] **Pipeline & CLI:** Boundary-fitted log-space `NozzlePINN` (`in_dim=8` Euler, `in_dim=9` NS with `bl_feat=0.03`) with hard axis symmetry (`src/models/pinn.py`), RAD & matched Rao-bell / CSV loaders (`src/data_generator/sampler.py`), Adam->L-BFGS trainer (`src/training/trainer.py`), multi-start $I_{sp}$ shape optimizer + physical wall shear stress (`src/optimization/shape_optimizer.py`), validation & plotting (`src/evaluation/validate.py`), web UI (`scripts/app.py` with `--host`/`--port`), literature benchmark (`scripts/benchmark_literature.py`), and CLI runner (`scripts/run_pipeline.py` with `--out` / altitude-tagged JSONs)
- [x] **Step 1 (Train):** Polished `artifacts/euler_pinn_v2.pt` (`800` Adam + `120` L-BFGS) and retrained `artifacts/ns_pinn_v2.pt` (`800` Adam + `80` L-BFGS, `bl_feat=0.03`)
- [x] **Step 2 (Validate):** Validated both checkpoints (`11/11` `pytest` passing); saved `artifacts/mach_contour.png` and `artifacts/literature_benchmark_report.csv`
- [x] **Step 3 (Optimize):** Generated `artifacts/optimized_rao_bell.json` (Euler vacuum, `Isp=289.85 s`), `artifacts/optimized_rao_bell_18340pa.json` (Euler 12 km, `Isp=272.73 s`), `artifacts/optimized_rao_bell_sea_level_101325pa.json` (Euler SL, `Isp=243.97 s`), and `artifacts/optimized_rao_bell_ns.json` (NS vacuum, `Isp=218.21 s`)

## Optional Post-Baseline Upgrades (Only If <5% Viscous CFD Accuracy Required)
- [ ] Full `3000`-epoch Adam + `500`-iteration L-BFGS Euler training (`config/nozzle_config.yaml` full budget)
- [ ] Anchor `loss_data` with 2D axisymmetric viscous CFD (OpenFOAM/SU2) to eliminate the `~10–14%` NS mass-flux deficit
- [ ] Full two-equation SST $k\text{-}\omega$ transport model (`k_turb`, `omega_turb` in `src/physics/navier_stokes.py`) if boundary-layer separation under high adverse pressure gradient is required
- [ ] Weak-Entropy finite-volume Godunov loss if modeling overexpanded internal shock trains

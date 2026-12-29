# Rocket_PINN — Differentiable Rao Bell Nozzle PINN & Shape Optimizer

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)

A **Physics-Informed Neural Network (PINN)** surrogate and gradient-based shape optimizer for **2D axisymmetric Thrust-Optimized Parabolic (Rao) bell rocket nozzles** (`P0 = 5.0 MPa`, `T0 = 3200 K`, `gamma = 1.22`, `R = 350 J/(kg·K)`).

---

## Key Results & Benchmarks

### 1. Surrogate Accuracy (vs. OpenFOAM 2D Axisymmetric Fields)
| Solver Formulation | Input Dim | Relative $L_2$ Velocity Error (`l2_u`) | Intended Use |
| :--- | :--- | :--- | :--- |
| **Euler PINN (`euler_pinn_v2`)** | 8 | **3.46%** | Quantitative thrust, $I_{sp}$, and shape optimization |
| **Navier–Stokes PINN (`ns_pinn_v2`)** | 9 (`bl_feat=0.03`) | **6.22%** | Qualitative viscous boundary-layer & shear trends |

### 2. Differentiable Shape Optimization Results (`Euler PINN`)
| Operating Regime | Ambient Pressure ($P_{amb}$) | Optimal Expansion Ratio ($\epsilon$) | $\theta_n$ / $\theta_e$ (deg) | Thrust ($F$) | Specific Impulse ($I_{sp}$) | Thrust Coeff ($C_f$) | Exit Mach ($M_e$) | Separation Penalty |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Vacuum** | `0 Pa` | **18.66** | 26.21° / 9.11° | **45,234.7 N** | **281.55 s** | 1.632 | 4.33 | `0.0` (No separation) |
| **Sea Level** | `101,325 Pa` | **9.18** | 21.88° / 13.89° | **42,034.3 N** | **237.87 s** | 1.517 | 3.21 | `0.0` (No separation) |

*Full optimization JSONs, OpenFOAM `blockMeshDict` cases, `mach_contour.png`, and literature benchmark reports are available in `artifacts/`.*

---

## Repository Structure
```text
Rocket_PINN/
├── src/
│   ├── physics/        # Axisymmetric Euler & Navier-Stokes residuals, gas properties, Rao geometry
│   ├── models/         # Differentiable PINN architecture (src/models/pinn.py)
│   ├── data_generator/ # Collocation & boundary samplers
│   ├── training/       # PINN training loop
│   ├── evaluation/     # Validation & contour plotting
│   └── optimization/   # Gradient-based Rao bell shape optimizer
├── scripts/            # CLI pipeline (run_pipeline.py), Web UI (app.py), literature benchmark
├── tests/              # Unit tests for geometry & physics residuals
├── config/             # Nozzle & solver YAML configuration (nozzle_config.yaml)
├── data/               # OpenFOAM 2D Rao bell reference fields & literature benchmarks
├── artifacts/          # Optimized nozzle JSONs, Mach contours, OpenFOAM blockMeshDicts
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Install Dependencies
```powershell
git clone https://github.com/harishsureshkumar1511-del/Rocket_PINN.git
cd Rocket_PINN

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run CLI Workflows (`scripts/run_pipeline.py`)
- **Validate a checkpoint & generate `artifacts/mach_contour.png`:**
  ```bash
  python scripts/run_pipeline.py --mode validate --euler --ckpt artifacts/euler_pinn_v2.pt
  ```
- **Optimize Rao bell contour (vacuum or sea-level):**
  ```bash
  python scripts/run_pipeline.py --mode optimize --euler --ckpt artifacts/euler_pinn_v2.pt --p-amb 0.0
  ```
- **Benchmark against `data/literature_benchmarks.csv`:**
  ```bash
  python scripts/benchmark_literature.py
  ```

### 3. Launch Interactive Web UI
```bash
python scripts/app.py --port 8081
```
Open `http://127.0.0.1:8081` in your browser.

---

## License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

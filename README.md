# Rocket_PINN — Differentiable Rao Bell Nozzle PINN & Shape Optimizer

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)

A **Physics-Informed Neural Network (PINN)** surrogate and gradient-based shape optimizer for **2D axisymmetric Thrust-Optimized Parabolic (Rao) bell rocket nozzles** (`P0 = 5.0 MPa`, `T0 = 3200 K`, `gamma = 1.22`, `R = 350 J/(kg·K)`).

---

## Key Results & Benchmarks

### 1. Surrogate Accuracy & Checkpoint Comparison (vs. OpenFOAM 2D Axisymmetric Fields)
| Model Checkpoint | Physics Formulation | Input Dim | Relative $L_2$ Velocity Error (`l2_u`) | Key Technical Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **`euler_pinn_v2.pt`** | **Inviscid Euler** (`src/physics/euler.py`) | **8** | **3.46%** | Solves steady 2D axisymmetric inviscid conservation (mass, radial/axial momentum, energy) with zero viscosity. Achieves the lowest $L_2$ error (**3.46%**) because shock/expansion waves in the supersonic core are sharply captured without boundary-layer stiffness. **Recommended for quantitative thrust, $I_{sp}$, and shape optimization.** |
| **`ns_pinn_v2.pt`** | **Viscous Navier–Stokes** (`src/physics/navier_stokes.py`) | **9** (`bl_feat=0.03`) | **6.22%** | Adds viscous shear stress, wall no-slip conditions, and a boundary-layer feature (`bl_feat=0.03`). The extra +2.76% $L_2$ error comes from steep velocity gradients near the nozzle wall. **Recommended for qualitative viscous boundary-layer & wall-shear trend analysis.** |

#### Key Model Checkpoints (Progression & Variants)
*(25+ `.pt` checkpoints were trained during iterative development; the 7 primary milestones are summarized below:)*
| Checkpoint | Formulation | Input Dim | Role & Key Milestone |
| :--- | :--- | :--- | :--- |
| **`euler_pinn_v2.pt`** | Inviscid Euler | 8 | Primary validated baseline (`l2_u = 3.46%`); used for thrust, $I_{sp}$, and shape optimization. |
| **`euler_pinn_v3.pt`** | Inviscid Euler | 8 | Refined 8-input Euler iteration with improved shock/expansion core stability. |
| **`euler_pinn_8k_mdot_v2.pt`** | Inviscid Euler | 8 | 8k-collocation fine-tuned variant enforcing strict throat mass-flow ($\dot{m}$) conservation. |
| **`euler_pinn_v4_11d.pt` – `v18_11d.pt`** | Inviscid Euler | 11 | Extended 11-input parametric family (`v4`–`v18`) covering broader geometric/operating variations. |
| **`ns_pinn_v2.pt`** | Viscous Navier–Stokes | 9 (`bl_feat=0.03`) | Primary viscous baseline (`l2_u = 6.22%`); captures wall boundary-layer & shear trends. |
| **`ns_pinn_v3.pt`** | Viscous Navier–Stokes | 9 | Updated viscous NS checkpoint with tuned wall-shear and separation sensitivity. |
| **`viscous_pinn_v1.pt`** | Viscous Navier–Stokes | 9 | Initial viscous PINN prototype used to benchmark boundary-layer stiffness vs. Euler. |

#### Why Euler vs. Navier–Stokes Differ
- **Inviscid Euler (`euler_pinn_v2.pt`):** Treats the core flow as frictionless ($\mu = 0$), making the PDE residuals smoother and easier for the PINN to converge—ideal for rapid parametric sweeps and gradient-based Rao bell contour optimization.
- **Viscous Navier–Stokes (`ns_pinn_v2.pt`):** Incorporates viscous dissipation and boundary-layer thickness (`bl_feat`), capturing near-wall momentum deficit and separation tendencies at the cost of higher training stiffness.

### 2. Differentiable Shape Optimization Results (`Euler PINN`)
| Operating Regime | Ambient Pressure ($P_{amb}$) | Optimal Expansion Ratio ($\epsilon$) | $\theta_n$ / $\theta_e$ (deg) | Thrust ($F$) | Specific Impulse ($I_{sp}$) | Thrust Coeff ($C_f$) | Exit Mach ($M_e$) | Separation Penalty |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Vacuum** | `0 Pa` | **18.66** | 26.21° / 9.11° | **45,234.7 N** | **281.55 s** | 1.632 | 4.33 | `0.0` (No separation) |
| **Sea Level** | `101,325 Pa` | **9.18** | 21.88° / 13.89° | **42,034.3 N** | **237.87 s** | 1.517 | 3.21 | `0.0` (No separation) |

*Full optimization JSONs, OpenFOAM `blockMeshDict` cases, `mach_contour.png`, and literature benchmark reports are available in `artifacts/`.*

### 3. Flow-Field Visualizations
| Euler Mach Contour | Unseen Navier–Stokes Mach Contour |
| :---: | :---: |
| ![Euler Mach Contour](artifacts/mach_contour.png) | ![NS Mach Contour](artifacts/test_unseen_ns_mach.png) |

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

### 3. Launch Interactive Web UI (`scripts/app.py`)
The repository includes a built-in Python HTTP/Web UI (`scripts/app.py`) that connects directly to the PyTorch PINN inference and shape-optimization backend:
- **How it works:** `scripts/app.py` loads the selected `.pt` checkpoint (`euler_pinn_v2.pt` or `ns_pinn_v2.pt`), evaluates the 2D axisymmetric flow field $(u, v, p, T, M)$ on the fly, computes thrust/$I_{sp}$/$C_f$, and renders interactive nozzle contours and Mach plots in the browser.
- **Start the server:**
  ```bash
  python scripts/app.py --port 8081
  ```
- Open **`http://127.0.0.1:8081`** in your browser.
- *(Note: Pre-trained `.pt` checkpoints are hosted on the [**v1.0.0 GitHub Release**](https://github.com/harishsureshkumar1511-del/Rocket_PINN/releases/tag/v1.0.0). Download `euler_pinn_v2.pt` and `ns_pinn_v2.pt` into `artifacts/` before launching the UI, or train your own via `python scripts/run_pipeline.py --mode train --euler`.)*

---

## License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

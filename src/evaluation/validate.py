"""
Validation & Plotting for Rao Parabolic Bell Nozzle PINN.

Computes:
  - Relative L2 errors against a matched Rao-bell isentropic quasi-1D baseline
  - 2D cross-sectional mass-flow conservation error (mdot_exit vs choked mdot*)
  - 2D exit vacuum thrust coefficient (C_F,vac) and exit pressure relative errors
  - Mach contour plot saved to artifacts/mach_contour.png
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
import torch
import torch.nn as nn

from src.data_generator.sampler import _solve_supersonic_mach, generate_rao_bell_quasi1d_batch
from src.optimization.shape_optimizer import evaluate_nozzle_performance
from src.physics.gas_properties import gamma_of_T
from src.physics.geometry import rao_bell_length, rao_bell_wall_radius


def validate_pinn(
    model: nn.Module,
    bounds: dict[str, list[float]] | None = None,
    out_dir: str = "artifacts",
    viscous: bool = True,
    cfd_ref: dict[str, float] | None = None,
    use_divergence_correction: bool = True,
) -> dict[str, float]:
    """Evaluate quasi-1D L2 errors plus 2D mass-flow, C_F, and exit pressure errors."""
    model.eval()
    device = next(model.parameters()).device
    use_bounds = bounds or getattr(model, "bounds", None) or {
        "r_t": [0.004, 0.08],
        "epsilon": [2.0, 40.0],
        "theta_n_deg": [20.0, 40.0],
        "theta_e_deg": [5.0, 15.0],
        "length_frac": [0.75, 0.90],
        "Rc_ratio": [0.625, 2.0],
    }
    batch = generate_rao_bell_quasi1d_batch(
        use_bounds,
        n_samples=512,
        P0=model.P0,
        T0=model.T0,
        R=model.R,
        gamma=model.gamma,
        device=device,
    )

    with torch.no_grad():
        rho, u, _, p = model(
            batch["x"], batch["r"],
            batch["r_t"], batch["epsilon"], batch["theta_n"], batch["theta_e"],
            batch["length_frac"], batch["Rc_ratio"],
        )
        l2_rho = float((torch.norm(rho - batch["rho"]) / (torch.norm(batch["rho"]) + 1e-8)).item())
        l2_u = float((torch.norm(u - batch["u"]) / (torch.norm(batch["u"]) + 1e-8)).item())
        l2_p = float((torch.norm(p - batch["p"]) / (torch.norm(batch["p"]) + 1e-8)).item())

        # 2D cross-sectional mass-flow, vacuum C_F, and exit pressure checks across geometry span
        g, P0, T0, R = model.gamma, model.P0, model.T0, model.R
        gp1 = g + 1.0
        g1 = g - 1.0
        rt_lo, rt_hi = use_bounds["r_t"]
        eps_lo, eps_hi = use_bounds["epsilon"]
        test_cases = [
            (rt_lo + 0.15 * (rt_hi - rt_lo), eps_lo + 0.15 * (eps_hi - eps_lo)),
            (rt_lo + 0.25 * (rt_hi - rt_lo), eps_lo + 0.60 * (eps_hi - eps_lo)),
            (rt_lo + 0.50 * (rt_hi - rt_lo), eps_lo + 0.45 * (eps_hi - eps_lo)),
            (rt_lo + 0.75 * (rt_hi - rt_lo), eps_lo + 0.25 * (eps_hi - eps_lo)),
            (rt_lo + 0.85 * (rt_hi - rt_lo), eps_lo + 0.80 * (eps_hi - eps_lo)),
        ]
        mdot_errs, cf_errs, pe_errs = [], [], []
        tn_mid = torch.tensor(0.5 * sum(use_bounds["theta_n_deg"]), device=device)
        te_mid = torch.tensor(0.5 * sum(use_bounds["theta_e_deg"]), device=device)
        lf_mid = torch.tensor(0.5 * sum(use_bounds.get("length_frac", [0.75, 0.90])), device=device)
        rc_mid = torch.tensor(0.5 * sum(use_bounds.get("Rc_ratio", [0.625, 2.0])), device=device)

        for rt_v, eps_v in test_cases:
            rt_t = torch.tensor(rt_v, device=device)
            eps_t = torch.tensor(eps_v, device=device)
            perf = evaluate_nozzle_performance(
                model, rt_t, eps_t, tn_mid, te_mid,
                length_frac=lf_mid, Rc_ratio=rc_mid, p_amb=0.0, viscous=viscous,
            )
            At = math.pi * (rt_v**2)
            mdot_star = P0 * At / math.sqrt(T0) * math.sqrt(g / R) * ((2.0 / gp1) ** (gp1 / (2.0 * g1)))
            m_e = _solve_supersonic_mach(eps_v, g)
            fac = 1.0 + 0.5 * g1 * (m_e**2)
            p_e_1d = P0 * (fac ** (-g / g1))
            u_e_1d = m_e * math.sqrt(g * R * (T0 / fac))
            lam = 0.5 * (1.0 + math.cos(math.radians(float(te_mid.item())))) if use_divergence_correction else 1.0
            cf_vac_1d = (lam * mdot_star * u_e_1d + p_e_1d * eps_v * At) / (P0 * At)

            ref_mdot = cfd_ref["mdot"] if (cfd_ref and "mdot" in cfd_ref) else mdot_star
            ref_cf = cfd_ref["cf"] if (cfd_ref and "cf" in cfd_ref) else cf_vac_1d
            ref_pe = cfd_ref["p_exit"] if (cfd_ref and "p_exit" in cfd_ref) else p_e_1d

            mdot_errs.append(abs(float(perf["mdot"].item()) - ref_mdot) / ref_mdot)
            cf_errs.append(abs(float(perf["cf"].item()) - ref_cf) / ref_cf)
            pe_errs.append(abs(float(perf["p_exit"].item()) - ref_pe) / ref_pe)

        # Generate 2D Mach contour for a nominal Rao bell
        rt = torch.tensor(0.04, device=device)
        eps = torch.tensor(20.0, device=device)
        tn = torch.tensor(28.0, device=device)
        te = torch.tensor(10.0, device=device)
        lf = torch.tensor(0.80, device=device)
        rc = torch.tensor(1.50, device=device)
        L = float(rao_bell_length(rt, eps, lf).item())

        nx_g, nr_g = 80, 30
        xs = torch.linspace(0.0, L, nx_g, device=device)
        X_list, R_list, M_list = [], [], []
        for x_val in xs:
            rw, _, _ = rao_bell_wall_radius(
                x_val.unsqueeze(0), rt, eps, tn, te, length_frac=lf, Rc_ratio=rc
            )
            rs = torch.linspace(0.0, float(rw.item()), nr_g, device=device)
            xv = torch.full_like(rs, float(x_val.item()))
            rh, uu, vv, pp = model(
                xv, rs,
                rt.expand_as(rs), eps.expand_as(rs),
                tn.expand_as(rs), te.expand_as(rs),
                lf.expand_as(rs), rc.expand_as(rs),
            )
            T_loc = pp / (rh * model.R)
            g_loc = gamma_of_T(T_loc, R=model.R, gamma_ref=model.gamma, T_ref=model.T0) if viscous else model.gamma
            mach = torch.sqrt(uu**2 + vv**2) / torch.sqrt(g_loc * pp / rh)
            X_list.append(xv.cpu().numpy())
            R_list.append(rs.cpu().numpy())
            M_list.append(mach.cpu().numpy())

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        cf = ax.contourf(np.array(X_list), np.array(R_list), np.array(M_list), levels=24, cmap="inferno")
        fig.colorbar(cf, ax=ax, label="Mach Number")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("r [m]")
        ax.set_title("Rao Bell Nozzle PINN — Mach Contour")
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "mach_contour.png", dpi=150)
        plt.close(fig)
    except ImportError as exc:
        warnings.warn(f"Skipping contour plot save because matplotlib/numpy unavailable: {exc}")

    return {
        "l2_rho": l2_rho,
        "l2_u": l2_u,
        "l2_p": l2_p,
        "mdot_rel_err": sum(mdot_errs) / len(mdot_errs),
        "cf_vac_rel_err": sum(cf_errs) / len(cf_errs),
        "p_exit_rel_err": sum(pe_errs) / len(pe_errs),
    }

"""
Frozen-PINN Gradient-Based Shape Optimizer for Rao Parabolic Bell Nozzles.

Freezes the trained NozzlePINN weights and optimizes the Rao bell contour
parameters (epsilon, theta_n_deg, theta_e_deg, length_frac, Rc_ratio, and
optionally r_t) in normalized [0, 1] coordinates via PyTorch autograd to maximize
specific impulse (I_sp) / thrust coefficient (C_F) while penalizing:
  - Flow separation (Summerfield criterion: p_exit < 0.4 * p_amb, plus viscous tau_w <= 0)
  - Structural surface area (mass proxy)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from src.physics.gas_properties import gamma_of_T, sutherland_viscosity
from src.physics.geometry import (
    compute_nozzle_surface_area,
    rao_bell_length,
    rao_bell_wall_radius,
)


def compute_wall_shear_stress(
    model: nn.Module,
    r_t: torch.Tensor,
    epsilon: torch.Tensor,
    theta_n_deg: torch.Tensor,
    theta_e_deg: torch.Tensor,
    length_frac: torch.Tensor | float = 0.80,
    Rc_ratio: torch.Tensor | float = 1.50,
    n_wall_pts: int = 32,
) -> torch.Tensor:
    """
    Evaluate physical tangential wall shear stress tau_w = mu(T) * du_tan / dn [Pa]
    along the bell wall. tau_w <= 0 indicates boundary-layer flow separation.
    Preserves full gradients w.r.t. all geometric design parameters.
    """
    device = r_t.device
    L = rao_bell_length(r_t, epsilon, length_frac)
    x_w = torch.linspace(0.05, 0.98, n_wall_pts, device=device) * L
    r_w, nx, nr = rao_bell_wall_radius(
        x_w, r_t, epsilon, theta_n_deg, theta_e_deg, length_frac=length_frac, Rc_ratio=Rc_ratio
    )

    tx, tr = nr, -nx
    delta = torch.clamp(0.002 * r_t, min=1e-5, max=2e-4)
    x_in = x_w - delta * nx
    r_in = torch.clamp(r_w - delta * nr, min=1e-5)

    lf_t = length_frac if isinstance(length_frac, torch.Tensor) else torch.tensor(length_frac, device=device)
    rc_t = Rc_ratio if isinstance(Rc_ratio, torch.Tensor) else torch.tensor(Rc_ratio, device=device)

    rho_in, u_in, v_in, p_in = model(
        x_in, r_in,
        r_t.expand_as(x_in), epsilon.expand_as(x_in),
        theta_n_deg.expand_as(x_in), theta_e_deg.expand_as(x_in),
        lf_t.expand_as(x_in), rc_t.expand_as(x_in),
    )
    T_in = p_in / (rho_in * model.R)
    mu_in = sutherland_viscosity(T_in)
    u_tan = u_in * tx + v_in * tr
    return mu_in * (u_tan / delta)


def evaluate_nozzle_performance(
    model: nn.Module,
    r_t: torch.Tensor,
    epsilon: torch.Tensor,
    theta_n_deg: torch.Tensor,
    theta_e_deg: torch.Tensor,
    length_frac: torch.Tensor | float = 0.80,
    Rc_ratio: torch.Tensor | float = 1.50,
    p_amb: float = 101325.0,
    n_exit_pts: int = 64,
    viscous: bool = True,
    P0: float | None = None,
    T0: float | None = None,
    gamma: float | None = None,
) -> dict[str, torch.Tensor]:
    """
    Integrate axial thrust F, mass flow m_dot, I_sp, and C_F at exit plane x = L.
    """
    device = r_t.device
    L = rao_bell_length(r_t, epsilon, length_frac)
    r_e = r_t * torch.sqrt(epsilon)

    r_pts = torch.linspace(0.0, 1.0, n_exit_pts, device=device) * r_e
    x_pts = L.expand_as(r_pts)
    lf_t = length_frac if isinstance(length_frac, torch.Tensor) else torch.tensor(length_frac, device=device)
    rc_t = Rc_ratio if isinstance(Rc_ratio, torch.Tensor) else torch.tensor(Rc_ratio, device=device)
    p0_val = float(P0) if P0 is not None else float(model.P0)
    t0_val = float(T0) if T0 is not None else float(model.T0)
    g_val = float(gamma) if gamma is not None else float(model.gamma)
    p0_t = torch.full_like(r_pts, p0_val) if P0 is not None else None
    t0_t = torch.full_like(r_pts, t0_val) if T0 is not None else None
    g_t = torch.full_like(r_pts, g_val) if gamma is not None else None

    rho, u, v, p = model(
        x_pts,
        r_pts,
        r_t.expand_as(r_pts),
        epsilon.expand_as(r_pts),
        theta_n_deg.expand_as(r_pts),
        theta_e_deg.expand_as(r_pts),
        lf_t.expand_as(r_pts),
        rc_t.expand_as(r_pts),
        P0=p0_t,
        T0=t0_t,
        gamma=g_t,
    )

    thrust_integrand = 2.0 * torch.pi * r_pts * (rho * u**2 + (p - p_amb))
    thrust = torch.trapezoid(thrust_integrand, r_pts)

    mdot_integrand = 2.0 * torch.pi * r_pts * (rho * u)
    mdot = torch.clamp(torch.trapezoid(mdot_integrand, r_pts), min=1e-8)
    isp = thrust / (mdot * 9.80665)
    cf = thrust / (p0_val * math.pi * (r_t**2))

    T = p / (rho * model.R)
    g = gamma_of_T(T, R=model.R, gamma_ref=g_val, T_ref=t0_val) if viscous else g_val
    a = torch.sqrt(g * p / rho)
    mach = torch.sqrt(u**2 + v**2) / a

    return {
        "thrust": thrust,
        "mdot": mdot,
        "isp": isp,
        "cf": cf,
        "p_exit": p.mean(),
        "mach_exit": mach.mean(),
    }


def evaluate_nozzle_thrust(
    model: nn.Module,
    r_t: torch.Tensor,
    epsilon: torch.Tensor,
    theta_n_deg: torch.Tensor,
    theta_e_deg: torch.Tensor,
    length_frac: torch.Tensor | float = 0.80,
    Rc_ratio: torch.Tensor | float = 1.50,
    p_amb: float = 101325.0,
    n_exit_pts: int = 64,
    viscous: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (thrust, mean_p_exit, mean_mach_exit) at nozzle exit plane x = L."""
    perf = evaluate_nozzle_performance(
        model, r_t, epsilon, theta_n_deg, theta_e_deg,
        length_frac=length_frac, Rc_ratio=Rc_ratio,
        p_amb=p_amb, n_exit_pts=n_exit_pts, viscous=viscous,
    )
    return perf["thrust"], perf["p_exit"], perf["mach_exit"]


def optimize_rao_bell(
    model: nn.Module,
    init_params: dict[str, float],
    bounds: dict[str, list[float]],
    p_amb: float = 101325.0,
    mass_weight: float = 0.05,
    steps: int = 150,
    lr: float = 0.05,
    optimize_rt: bool = False,
    viscous: bool = True,
) -> dict[str, float]:
    """
    Optimize Rao bell shape parameters in normalized sigmoid [0, 1] coordinates
    with frozen PINN weights, maximizing specific impulse I_sp subject to
    Summerfield/shear separation penalties and normalized wall surface-area cost.
    """
    model.eval()
    prev_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        device = next(model.parameters()).device
        all_keys = ("r_t", "epsilon", "theta_n_deg", "theta_e_deg", "length_frac", "Rc_ratio")
        defaults = {
            "r_t": 0.04, "epsilon": 20.0, "theta_n_deg": 28.0,
            "theta_e_deg": 10.0, "length_frac": 0.80, "Rc_ratio": 1.50,
        }

        def _inv_sigmoid(val: float, lo: float, hi: float) -> torch.Tensor:
            frac = min(max((val - lo) / max(hi - lo, 1e-8), 1e-3), 1.0 - 1e-3)
            return torch.tensor(math.log(frac / (1.0 - frac)), device=device, dtype=torch.float32)

        latents: dict[str, torch.Tensor] = {}
        fixed: dict[str, torch.Tensor] = {}
        for k in all_keys:
            lo, hi = bounds.get(k, [defaults[k] * 0.8, defaults[k] * 1.2])
            val = float(init_params.get(k, defaults[k]))
            if k == "r_t" and not optimize_rt:
                fixed[k] = torch.tensor(min(max(val, lo), hi), device=device, dtype=torch.float32)
            else:
                z = _inv_sigmoid(val, lo, hi).requires_grad_(True)
                latents[k] = z

        def _unpack() -> dict[str, torch.Tensor]:
            out = dict(fixed)
            for k, z in latents.items():
                lo, hi = bounds.get(k, [defaults[k] * 0.8, defaults[k] * 1.2])
                out[k] = lo + (hi - lo) * torch.sigmoid(z)
            return out

        # Reference wall area for O(1) mass penalty normalization
        with torch.no_grad():
            p0 = _unpack()
            area_ref = torch.clamp(
                compute_nozzle_surface_area(
                    p0["r_t"], p0["epsilon"], p0["theta_n_deg"], p0["theta_e_deg"],
                    length_frac=p0["length_frac"], Rc_ratio=p0["Rc_ratio"],
                ),
                min=1e-4,
            )

        opt = torch.optim.Adam(list(latents.values()), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            prm = _unpack()
            perf = evaluate_nozzle_performance(
                model, prm["r_t"], prm["epsilon"], prm["theta_n_deg"], prm["theta_e_deg"],
                length_frac=prm["length_frac"], Rc_ratio=prm["Rc_ratio"],
                p_amb=p_amb, viscous=viscous,
            )
            area_wall = compute_nozzle_surface_area(
                prm["r_t"], prm["epsilon"], prm["theta_n_deg"], prm["theta_e_deg"],
                length_frac=prm["length_frac"], Rc_ratio=prm["Rc_ratio"],
            )

            # Dimensionless separation penalties: Summerfield + viscous wall shear
            p_crit = max(0.4 * p_amb, 1.0)
            sep_pressure = torch.relu((p_crit - perf["p_exit"]) / p_crit).pow(2) * 5.0
            if viscous:
                tau_w = compute_wall_shear_stress(
                    model, prm["r_t"], prm["epsilon"], prm["theta_n_deg"], prm["theta_e_deg"],
                    length_frac=prm["length_frac"], Rc_ratio=prm["Rc_ratio"],
                )
                sep_shear = torch.relu(-tau_w / 100.0).pow(2).mean()
            else:
                sep_shear = torch.tensor(0.0, device=device)

            loss = -perf["isp"] / 300.0 + sep_pressure + sep_shear + mass_weight * (area_wall / area_ref)
            loss.backward()
            opt.step()

        with torch.no_grad():
            prm = _unpack()
            perf = evaluate_nozzle_performance(
                model, prm["r_t"], prm["epsilon"], prm["theta_n_deg"], prm["theta_e_deg"],
                length_frac=prm["length_frac"], Rc_ratio=prm["Rc_ratio"],
                p_amb=p_amb, viscous=viscous,
            )
            area_wall = compute_nozzle_surface_area(
                prm["r_t"], prm["epsilon"], prm["theta_n_deg"], prm["theta_e_deg"],
                length_frac=prm["length_frac"], Rc_ratio=prm["Rc_ratio"],
            )
            p_crit = max(0.4 * p_amb, 1.0)
            sep_pressure = float(torch.relu((p_crit - perf["p_exit"]) / p_crit).pow(2).item() * 5.0)
            if viscous:
                tau_w = compute_wall_shear_stress(
                    model, prm["r_t"], prm["epsilon"], prm["theta_n_deg"], prm["theta_e_deg"],
                    length_frac=prm["length_frac"], Rc_ratio=prm["Rc_ratio"],
                )
                sep_shear = float(torch.relu(-tau_w / 100.0).pow(2).mean().item())
            else:
                sep_shear = 0.0
            objective = float(
                (-perf["isp"] / 300.0 + sep_pressure + sep_shear + mass_weight * (area_wall / area_ref)).item()
            )

        return {
            "r_t": float(prm["r_t"].item()),
            "epsilon": float(prm["epsilon"].item()),
            "theta_n_deg": float(prm["theta_n_deg"].item()),
            "theta_e_deg": float(prm["theta_e_deg"].item()),
            "length_frac": float(prm["length_frac"].item()),
            "Rc_ratio": float(prm["Rc_ratio"].item()),
            "surface_area_m2": float(area_wall.item()),
            "thrust_N": float(perf["thrust"].item()),
            "mdot_kg_s": float(perf["mdot"].item()),
            "isp_s": float(perf["isp"].item()),
            "cf": float(perf["cf"].item()),
            "p_exit_Pa": float(perf["p_exit"].item()),
            "mach_exit": float(perf["mach_exit"].item()),
            "sep_penalty": sep_pressure + sep_shear,
            "objective": objective,
        }
    finally:
        for p, rg in zip(model.parameters(), prev_req_grad):
            p.requires_grad_(rg)


def multi_start_optimize_rao_bell(
    model: nn.Module,
    bounds: dict[str, list[float]],
    n_starts: int = 4,
    p_amb: float = 101325.0,
    mass_weight: float = 0.05,
    steps: int = 150,
    lr: float = 0.05,
    optimize_rt: bool = False,
    viscous: bool = True,
) -> dict[str, float]:
    """Run optimize_rao_bell from multiple initial guesses and return the lowest-objective design."""
    best: dict[str, float] | None = None
    keys = ("r_t", "epsilon", "theta_n_deg", "theta_e_deg", "length_frac", "Rc_ratio")
    rt_mid = 0.5 * (bounds["r_t"][0] + bounds["r_t"][1])
    for i in range(n_starts):
        frac = (i + 1) / (n_starts + 1)
        init = {
            k: (rt_mid if (k == "r_t" and not optimize_rt) else bounds[k][0] + frac * (bounds[k][1] - bounds[k][0]))
            for k in keys if k in bounds
        }
        cand = optimize_rao_bell(
            model, init, bounds,
            p_amb=p_amb, mass_weight=mass_weight, steps=steps, lr=lr,
            optimize_rt=optimize_rt, viscous=viscous,
        )
        if best is None or cand["objective"] < best["objective"]:
            best = cand
    assert best is not None
    return best

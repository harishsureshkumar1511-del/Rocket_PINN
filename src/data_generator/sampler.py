"""
Collocation, Boundary, and Adaptive (RAD) Samplers for Rao Bell Nozzles.

Generates:
  - Interior collocation points (x, r) inside 0 <= x <= L, 0 <= r <= r_w(x),
    biased toward the throat (x ~ 0) where gradients are steepest.
  - Wall boundary points (x, r_w(x)) with outward normals (nx, nr).
  - Throat/inlet points (x = 0, 0 <= r <= r_t) for 2D transonic anchoring.
  - Symmetry axis points (0 <= x <= L, r = 0) where radial velocity v = 0.
  - Outlet plane points (x = L, 0 <= r <= r_e).
  - Matched quasi-1D Rao bell & verified CSV data loaders.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq

from src.physics.geometry import rao_bell_length, rao_bell_wall_radius


def sample_design_params(
    n: int,
    bounds: dict[str, list[float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample all 6 Rao bell design parameters uniformly within config bounds."""
    def _u(key: str, default_lo: float, default_hi: float) -> torch.Tensor:
        lo, hi = bounds.get(key, [default_lo, default_hi])
        return lo + (hi - lo) * torch.rand(n, device=device)

    return (
        _u("r_t", 0.004, 0.08),
        _u("epsilon", 2.0, 40.0),
        _u("theta_n_deg", 20.0, 40.0),
        _u("theta_e_deg", 5.0, 15.0),
        _u("length_frac", 0.75, 0.90),
        _u("Rc_ratio", 0.625, 2.0),
    )


def sample_gas_params(
    n: int,
    bounds: dict[str, list[float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (P0, T0, gamma) uniformly within bounds for universal 11D Euler training."""
    p0_lo, p0_hi = bounds.get("P0", [0.5e6, 16.0e6])
    t0_lo, t0_hi = bounds.get("T0", [300.0, 3800.0])
    g_lo, g_hi = bounds.get("gamma", [1.15, 1.41])
    p0 = p0_lo + (p0_hi - p0_lo) * torch.rand(n, device=device)
    t0 = t0_lo + (t0_hi - t0_lo) * torch.rand(n, device=device)
    gamma = g_lo + (g_hi - g_lo) * torch.rand(n, device=device)
    return p0, t0, gamma


def sample_interior_points(
    n: int,
    bounds: dict[str, list[float]],
    device: torch.device,
    throat_bias: float = 1.8,
    universal_gas: bool = False,
) -> dict[str, torch.Tensor]:
    """Sample interior (x, r) points with throat_bias > 1 concentrating near throat."""
    r_t, eps, tn, te, lf, rc = sample_design_params(n, bounds, device)
    L = rao_bell_length(r_t, eps, lf)

    # s = u^throat_bias concentrates points near x = 0 (the throat)
    s = torch.rand(n, device=device) ** throat_bias
    x = s * L
    r_w, _, _ = rao_bell_wall_radius(x, r_t, eps, tn, te, length_frac=lf, Rc_ratio=rc)
    # 70% core interior + 30% near-wall boundary-layer clustering
    n_bl = int(0.30 * n)
    r_frac_core = 0.005 + 0.99 * torch.rand(n - n_bl, device=device)
    r_frac_bl = 1.0 - 0.15 * (torch.rand(n_bl, device=device) ** 2)
    r_frac = torch.cat([r_frac_core, r_frac_bl], dim=0)[torch.randperm(n, device=device)]
    r = r_frac * r_w

    x = x.detach().requires_grad_(True)
    r = r.detach().requires_grad_(True)
    out = {
        "x": x,
        "r": r,
        "r_t": r_t,
        "epsilon": eps,
        "theta_n": tn,
        "theta_e": te,
        "length_frac": lf,
        "Rc_ratio": rc,
    }
    if universal_gas:
        p0_g, t0_g, g_g = sample_gas_params(n, bounds, device)
        out["P0"] = p0_g
        out["T0"] = t0_g
        out["gamma"] = g_g
    return out


def resample_rad(
    model: torch.nn.Module,
    n_select: int,
    bounds: dict[str, list[float]],
    device: torch.device,
    residual_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None = None,
    pool_multiplier: int = 4,
    universal_gas: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Residual-based Adaptive Distribution (RAD):
    Sample a dense candidate pool, score by normalized PDE residual magnitude
    (or velocity/log-pressure gradients if residual_fn is omitted), and resample
    n_select points proportional to difficulty.
    """
    pool = sample_interior_points(
        n_select * pool_multiplier, bounds, device, throat_bias=1.3, universal_gas=universal_gas
    )
    if residual_fn is not None:
        n_pool = pool["x"].shape[0]
        chunk_size = 4096
        chunks = []
        for start in range(0, n_pool, chunk_size):
            end = min(start + chunk_size, n_pool)
            sub_pool = {k: v[start:end] for k, v in pool.items()}
            chunks.append(residual_fn(sub_pool).detach())
        res_mag = torch.cat(chunks, dim=0)
    else:
        _, u, _, p = model(
            pool["x"], pool["r"], pool["r_t"], pool["epsilon"],
            pool["theta_n"], pool["theta_e"], pool["length_frac"], pool["Rc_ratio"],
        )
        du_dx = torch.autograd.grad(u, pool["x"], torch.ones_like(u), retain_graph=True)[0]
        dlogp_dx = torch.autograd.grad(torch.log(p), pool["x"], torch.ones_like(p), retain_graph=False)[0]
        res_mag = (du_dx.abs() / model.a0 + dlogp_dx.abs()).detach()

    weights = torch.clamp(res_mag, min=1e-8)
    probs = weights / weights.sum()
    idx = torch.multinomial(probs, n_select, replacement=False)

    out = {k: v[idx].detach() for k, v in pool.items()}
    out["x"].requires_grad_(True)
    out["r"].requires_grad_(True)
    return out


def _solve_supersonic_mach(area_ratio: float, gamma: float) -> float:
    """Solve isentropic A/At = f(M, gamma) for supersonic M >= 1."""
    if area_ratio <= 1.0 + 1e-8:
        return 1.0
    g1 = gamma - 1.0
    gp1 = gamma + 1.0
    return float(
        brentq(
            lambda m: (1.0 / m) * (((2.0 / gp1) * (1.0 + 0.5 * g1 * m * m)) ** (gp1 / (2.0 * g1))) - area_ratio,
            1.0 + 1e-6,
            25.0,
            xtol=1e-8,
        )
    )


def load_quasi1d_data_batch(
    csv_path: str = "Rocket/synthetic_quasi1d_nozzle_fields.csv",
    n_samples: int = 512,
    device: torch.device | None = None,
    P0: float = 5.0e6,
    T0: float = 3200.0,
    R: float = 350.0,
    gamma_target: float = 1.22,
    eps_bounds: tuple[float, float] = (2.0, 40.0),
    r_t_default: float = 0.04,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """
    Load a physically matched divergent-section batch from synthetic_quasi1d_nozzle_fields.csv,
    mapping actual CSV columns (x_over_Rt, eps, gamma, Mach, p_over_p0, T_over_T0, rho_over_rho0)
    into strict SI units. Note: this CSV represents conical nozzles (alpha_div_deg), not Rao bells.
    """
    device = device or torch.device("cpu")
    df = pd.read_csv(csv_path)
    required = {
        "x_over_Rt", "eps", "gamma", "Mach",
        "p_over_p0", "T_over_T0", "rho_over_rho0", "alpha_div_deg", "Rd_over_Rt",
    }
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing expected columns in {csv_path}: {sorted(missing)}")

    mask = (
        (df["x_over_Rt"] >= 0.0)
        & (df["eps"] >= eps_bounds[0])
        & (df["eps"] <= eps_bounds[1])
        & ((df["gamma"] - gamma_target).abs() <= 0.04)
    )
    df_filt = df.loc[mask]
    if df_filt.empty:
        raise ValueError(f"No rows match divergent eps={eps_bounds}, gamma~{gamma_target} in {csv_path}")

    df_sub = df_filt.sample(n=min(n_samples, len(df_filt)), random_state=seed)
    rho0 = P0 / (R * T0)

    x_nd = df_sub["x_over_Rt"].to_numpy(dtype=float)
    eps = df_sub["eps"].to_numpy(dtype=float)
    g = df_sub["gamma"].to_numpy(dtype=float)
    mach = df_sub["Mach"].to_numpy(dtype=float)
    p_r = df_sub["p_over_p0"].to_numpy(dtype=float)
    T_r = df_sub["T_over_T0"].to_numpy(dtype=float)
    rho_r = df_sub["rho_over_rho0"].to_numpy(dtype=float)
    alpha = df_sub["alpha_div_deg"].to_numpy(dtype=float)
    rd_rt = df_sub["Rd_over_Rt"].to_numpy(dtype=float)

    T = T_r * T0
    a = np.sqrt(g * R * T)
    u = mach * a
    p = p_r * P0
    rho = rho_r * rho0

    def _to_t(arr: np.ndarray | float) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float32, device=device)

    n_rows = len(df_sub)
    return {
        "x": _to_t(x_nd * r_t_default),
        "r": torch.zeros(n_rows, dtype=torch.float32, device=device),
        "r_t": torch.full((n_rows,), r_t_default, dtype=torch.float32, device=device),
        "epsilon": _to_t(eps),
        "theta_n": _to_t(alpha),
        "theta_e": _to_t(alpha),
        "length_frac": torch.ones(n_rows, dtype=torch.float32, device=device),
        "Rc_ratio": _to_t(np.clip(rd_rt, 0.625, 2.0)),
        "rho": _to_t(rho),
        "u": _to_t(u),
        "p": _to_t(p),
    }


def load_openfoam_2d_data_batch(
    csv_path: str = "data/openfoam_2d_rao_bell_fields.csv",
    n_samples: int = 2048,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Load 2D axisymmetric OpenFOAM (kOmegaSST) cell-center fields for loss_data anchoring."""
    device = device or torch.device("cpu")
    df = pd.read_csv(csv_path)
    required = {"x", "r", "rho", "u", "v", "p", "r_t", "epsilon", "theta_n", "theta_e", "length_frac", "Rc_ratio"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing expected columns in {csv_path}: {sorted(missing)}")
    df_sub = df.sample(n=min(n_samples, len(df)), random_state=seed)

    def _to_t(col: str) -> torch.Tensor:
        return torch.as_tensor(df_sub[col].to_numpy(dtype=float), dtype=torch.float32, device=device)

    return {
        "x": _to_t("x"),
        "r": _to_t("r"),
        "r_t": _to_t("r_t"),
        "epsilon": _to_t("epsilon"),
        "theta_n": _to_t("theta_n"),
        "theta_e": _to_t("theta_e"),
        "length_frac": _to_t("length_frac"),
        "Rc_ratio": _to_t("Rc_ratio"),
        "rho": _to_t("rho"),
        "u": _to_t("u"),
        "v": _to_t("v"),
        "p": _to_t("p"),
    }


def generate_rao_bell_quasi1d_batch(
    bounds: dict[str, list[float]],
    n_samples: int = 512,
    P0: float = 5.0e6,
    T0: float = 3200.0,
    R: float = 350.0,
    gamma: float = 1.22,
    device: torch.device | None = None,
    universal_gas: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Generate an exact isentropic quasi-1D validation/anchoring batch evaluated directly
    on the Rao bell contour r_w(x) within config bounds and at exact gas properties.
    """
    device = device or torch.device("cpu")
    r_t, eps, tn, te, lf, rc = sample_design_params(n_samples, bounds, device)
    L = rao_bell_length(r_t, eps, lf)
    s = 0.02 + 0.98 * torch.rand(n_samples, device=device)
    x = s * L
    with torch.no_grad():
        r_w, _, _ = rao_bell_wall_radius(x, r_t, eps, tn, te, length_frac=lf, Rc_ratio=rc)

    area_ratios = (r_w / r_t).pow(2).cpu().numpy()
    if universal_gas:
        p0_t, t0_t, g_t = sample_gas_params(n_samples, bounds, device)
        p0_np = p0_t.cpu().numpy()
        t0_np = t0_t.cpu().numpy()
        g_np = g_t.cpu().numpy()
        mach_np = np.array([_solve_supersonic_mach(float(ar), float(gv)) for ar, gv in zip(area_ratios, g_np)])
        factor = 1.0 + 0.5 * (g_np - 1.0) * mach_np**2
        T_np = t0_np / factor
        p_np = p0_np * (factor ** (-g_np / (g_np - 1.0)))
        rho0_np = p0_np / (R * t0_np)
        rho_np = rho0_np * (factor ** (-1.0 / (g_np - 1.0)))
        u_np = mach_np * np.sqrt(g_np * R * T_np)
        out_gas = {"P0": p0_t, "T0": t0_t, "gamma": g_t}
    else:
        mach_np = np.array([_solve_supersonic_mach(float(ar), gamma) for ar in area_ratios])
        factor = 1.0 + 0.5 * (gamma - 1.0) * mach_np**2
        T_np = T0 / factor
        p_np = P0 * (factor ** (-gamma / (gamma - 1.0)))
        rho0 = P0 / (R * T0)
        rho_np = rho0 * (factor ** (-1.0 / (gamma - 1.0)))
        u_np = mach_np * np.sqrt(gamma * R * T_np)
        out_gas = {}

    return {
        "x": x,
        "r": torch.zeros(n_samples, dtype=torch.float32, device=device),
        "r_t": r_t,
        "epsilon": eps,
        "theta_n": tn,
        "theta_e": te,
        "length_frac": lf,
        "Rc_ratio": rc,
        "rho": torch.tensor(rho_np, dtype=torch.float32, device=device),
        "u": torch.tensor(u_np, dtype=torch.float32, device=device),
        "p": torch.tensor(p_np, dtype=torch.float32, device=device),
        **out_gas,
    }


def sample_boundary_points(
    n: int,
    bounds: dict[str, list[float]],
    device: torch.device,
    universal_gas: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    """Sample wall, throat (x=0), symmetry axis (r=0), and outlet (x=L) boundary points."""
    # Wall points (biased slightly toward throat; avoid x=0 corner singularity for viscous no-slip)
    rt_w, eps_w, tn_w, te_w, lf_w, rc_w = sample_design_params(n, bounds, device)
    L_w = rao_bell_length(rt_w, eps_w, lf_w)
    x_w = (0.005 + 0.995 * (torch.rand(n, device=device) ** 1.4)) * L_w
    r_w, nx_w, nr_w = rao_bell_wall_radius(x_w, rt_w, eps_w, tn_w, te_w, length_frac=lf_w, Rc_ratio=rc_w)

    # Throat points (x = 0)
    rt_t, eps_t, tn_t, te_t, lf_t, rc_t = sample_design_params(n, bounds, device)
    x_t = torch.zeros(n, device=device)
    r_t_pts = torch.rand(n, device=device) * rt_t

    # Axis points (r = 0)
    rt_a, eps_a, tn_a, te_a, lf_a, rc_a = sample_design_params(n, bounds, device)
    L_a = rao_bell_length(rt_a, eps_a, lf_a)
    x_a = torch.rand(n, device=device) * L_a
    r_a = torch.zeros(n, device=device)

    # Outlet points (x = L)
    rt_o, eps_o, tn_o, te_o, lf_o, rc_o = sample_design_params(n, bounds, device)
    L_o = rao_bell_length(rt_o, eps_o, lf_o)
    r_e_o = rt_o * torch.sqrt(eps_o)
    x_o = L_o
    r_o = torch.rand(n, device=device) * r_e_o

    out = {
        "wall": {
            "x": x_w.detach(), "r": r_w.detach(), "nx": nx_w.detach(), "nr": nr_w.detach(),
            "r_t": rt_w, "epsilon": eps_w, "theta_n": tn_w, "theta_e": te_w,
            "length_frac": lf_w, "Rc_ratio": rc_w,
        },
        "throat": {
            "x": x_t, "r": r_t_pts, "r_t": rt_t, "epsilon": eps_t,
            "theta_n": tn_t, "theta_e": te_t, "length_frac": lf_t, "Rc_ratio": rc_t,
        },
        "axis": {
            "x": x_a, "r": r_a, "r_t": rt_a, "epsilon": eps_a,
            "theta_n": tn_a, "theta_e": te_a, "length_frac": lf_a, "Rc_ratio": rc_a,
        },
        "outlet": {
            "x": x_o, "r": r_o, "r_t": rt_o, "epsilon": eps_o,
            "theta_n": tn_o, "theta_e": te_o, "length_frac": lf_o, "Rc_ratio": rc_o,
        },
    }
    if universal_gas:
        for key in out:
            p0_g, t0_g, g_g = sample_gas_params(n, bounds, device)
            out[key]["P0"] = p0_g
            out[key]["T0"] = t0_g
            out[key]["gamma"] = g_g
    return out

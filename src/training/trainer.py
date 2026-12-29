"""
Two-Stage PINN Trainer (Adam -> L-BFGS) for Rao Parabolic Bell Nozzles.

Combines:
  1. Properly nondimensionalized 2D axisymmetric Navier-Stokes or Euler residuals.
  2. Wall BC: impermeability (Euler) or smoothed no-slip + adiabatic dT/dn=0 (NS).
  3. Symmetry axis BC: du/dr = 0, d(log p)/dr = 0 at r = 0 (v = 0 hard-enforced).
  4. Sauer 2D transonic throat profile with isentropic radial p_t(r), rho_t(r).
  5. Supersonic outlet branch selector & optional weak-entropy admissibility.
  6. RAD adaptive resampling and smooth artificial-viscosity continuation.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
import torch
import torch.nn as nn

from src.data_generator.sampler import (
    resample_rad,
    sample_boundary_points,
    sample_interior_points,
)
from src.physics.euler import (
    _grad,
    euler_2d_axisymmetric_residuals,
    weak_entropy_admissibility_loss,
)
from src.physics.gas_properties import gamma_of_T
from src.physics.geometry import rao_bell_length, rao_bell_wall_radius
from src.physics.navier_stokes import navier_stokes_2d_axisymmetric_residuals


def sauer_transonic_throat_profile(
    r: torch.Tensor,
    r_t: torch.Tensor,
    a_star: float | torch.Tensor,
    gamma: float,
    Rc_ratio: float | torch.Tensor = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sauer's 2D axisymmetric analytical transonic throat profile at x = 0.
    Uses exact axisymmetric perturbation scale du_norm = (r_t / (2 * Rc)) * (eta^2 - 0.5).
    """
    Rc = Rc_ratio * r_t
    eta = r / torch.clamp(r_t, min=1e-4)
    du_norm = (r_t / (2.0 * torch.clamp(Rc, min=1e-4))) * (eta**2 - 0.5)
    u_sauer = a_star * (1.0 + du_norm)
    v_sauer = a_star * (r / torch.clamp(Rc, min=1e-4)) * 0.5 * (1.0 - 0.25 * eta**2)
    return u_sauer, v_sauer


def compute_pinn_loss(
    model: nn.Module,
    interior: dict[str, torch.Tensor],
    bcs: dict[str, dict[str, torch.Tensor]],
    gamma: float,
    P0: float,
    T0: float,
    R: float,
    viscous: bool = True,
    data_batch: dict[str, torch.Tensor] | None = None,
    c_art: float = 0.02,
    noslip_weight: float = 0.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite physics + boundary loss with consistent O(1) nondimensionalization."""
    rho0 = P0 / (R * T0)
    a0 = math.sqrt(gamma * R * T0)

    # 1. Interior PDE residuals
    r_t_i = interior["r_t"]
    eps_i = interior["epsilon"]
    tn_i = interior["theta_n"]
    te_i = interior["theta_e"]
    lf_i = interior["length_frac"]
    rc_i = interior["Rc_ratio"]

    p0_i = interior.get("P0")
    t0_i = interior.get("T0")
    g_i = interior.get("gamma")
    univ = (not viscous) and (getattr(model, "in_dim", 8) >= 11) and (p0_i is not None)

    def _m_call(d: dict[str, torch.Tensor], x_t: torch.Tensor, r_t_pt: torch.Tensor, sl: slice | None = None):
        if univ:
            if sl is not None:
                return model(
                    x_t, r_t_pt, d["r_t"][sl], d["epsilon"][sl], d["theta_n"][sl], d["theta_e"][sl],
                    d["length_frac"][sl], d["Rc_ratio"][sl], d["P0"][sl], d["T0"][sl], d["gamma"][sl],
                )
            return model(
                x_t, r_t_pt, d["r_t"], d["epsilon"], d["theta_n"], d["theta_e"],
                d["length_frac"], d["Rc_ratio"], d["P0"], d["T0"], d["gamma"],
            )
        if sl is not None:
            return model(
                x_t, r_t_pt, d["r_t"][sl], d["epsilon"][sl], d["theta_n"][sl], d["theta_e"][sl],
                d["length_frac"][sl], d["Rc_ratio"][sl],
            )
        return model(
            x_t, r_t_pt, d["r_t"], d["epsilon"], d["theta_n"], d["theta_e"],
            d["length_frac"], d["Rc_ratio"],
        )

    rho, u, v, p = _m_call(interior, interior["x"], interior["r"])
    L_i = rao_bell_length(r_t_i, eps_i, lf_i)
    r_w_i, _, _ = rao_bell_wall_radius(
        interior["x"], r_t_i, eps_i, tn_i, te_i, length_frac=lf_i, Rc_ratio=rc_i
    )

    if viscous:
        res_m, res_x, res_r, res_e = navier_stokes_2d_axisymmetric_residuals(
            interior["x"], interior["r"], rho, u, v, p,
            R=R, gamma_ref=gamma, T_ref=T0, c_art=c_art,
            r_w=r_w_i.detach(), r_t=r_t_i.detach(),
        )
    else:
        g_arg = g_i if univ else gamma
        res_m, res_x, res_r, res_e = euler_2d_axisymmetric_residuals(
            interior["x"], interior["r"], rho, u, v, p, gamma=g_arg
        )

    # Local pressure/momentum/flux scaling keeps PDE residuals O(1) from 5 MPa throat down to 5 kPa exit
    r_ratio = torch.clamp(r_t_i / torch.clamp(L_i, min=1e-4), min=1e-3)
    p0_loc = p0_i if univ else P0
    t0_loc = t0_i if univ else T0
    g_loc = g_i if univ else gamma
    rho0_loc = p0_loc / (R * t0_loc)
    a0_loc = torch.sqrt(g_loc * R * t0_loc) if univ else a0
    p_dyn_loc = torch.clamp(p + rho * (u**2), min=0.02 * p0_loc).detach()
    rho_u_loc = torch.clamp(rho * torch.clamp(u.abs(), min=0.1 * a0_loc), min=0.02 * rho0_loc * a0_loc).detach()
    scale_m = rho_u_loc * r_ratio
    scale_mom = p_dyn_loc / torch.clamp(L_i, min=1e-4)
    scale_e = rho_u_loc * (a0_loc**2) * r_ratio

    loss_pde = (
        2.0 * (res_m / scale_m).pow(2).mean()
        + 3.0 * (res_x / scale_mom).pow(2).mean()
        + 3.0 * (res_r / scale_mom).pow(2).mean()
        + (res_e / scale_e).pow(2).mean()
    )
    loss_ent = weak_entropy_admissibility_loss(
        interior["x"], interior["r"], rho, u, v, p, gamma=g_loc, scale=scale_m
    )

    # 2. Wall BC: impermeability (Euler) or blended no-slip + adiabatic dT/dn = 0 (NS)
    w = bcs["wall"]
    wx = w["x"].detach().requires_grad_(True)
    wr = w["r"].detach().requires_grad_(True)
    rho_w, u_w, v_w, p_w = _m_call(w, wx, wr)
    L_w = rao_bell_length(w["r_t"], w["epsilon"], w["length_frac"])
    if viscous:
        # Smooth relaxation at x -> 0 avoids contradicting transonic throat core at (0, r_t)
        visc_blend = torch.clamp(wx / (0.04 * L_w), 0.0, 1.0)
        T_w = p_w / (rho_w * R)
        dT_dn = _grad(T_w, wx) * w["nx"] + _grad(T_w, wr) * w["nr"]
        scale_Tgrad = T0 / torch.clamp(L_w, min=1e-4)
        loss_wall = (
            ((u_w * w["nx"] + v_w * w["nr"]) / a0).pow(2).mean()
            + noslip_weight * (visc_blend * (u_w / a0)).pow(2).mean()
            + noslip_weight * (visc_blend * (v_w / a0)).pow(2).mean()
            + 0.5 * (dT_dn / scale_Tgrad).pow(2).mean()
        )
    else:
        loss_wall = ((u_w * w["nx"] + v_w * w["nr"]) / a0).pow(2).mean()

    # 3. Symmetry axis (r = 0): v = 0 is hard-enforced; enforce du/dr = 0 & d(log p)/dr = 0
    ax = bcs["axis"]
    ax_r = ax["r"].detach().requires_grad_(True)
    _, u_a, _, p_a = _m_call(ax, ax["x"], ax_r)
    L_a = rao_bell_length(ax["r_t"], ax["epsilon"], ax["length_frac"])
    du_dr_a = _grad(u_a, ax_r)
    dlogp_dr_a = _grad(torch.log(p_a), ax_r)
    loss_axis = (
        (du_dr_a * L_a / a0).pow(2).mean()
        + (dlogp_dr_a * L_a).pow(2).mean()
    )

    # 4. Throat 2D transonic condition (Sauer + radially consistent isentropic p_t, rho_t)
    th = bcs["throat"]
    rho_t, u_t, v_t, p_t = _m_call(th, th["x"], th["r"])
    p0_th = th["P0"] if univ else P0
    t0_th = th["T0"] if univ else T0
    g_th = th["gamma"] if univ else gamma
    rho0_th = p0_th / (R * t0_th)
    a_star = torch.sqrt(g_th * R * t0_th * (2.0 / (g_th + 1.0))) if univ else math.sqrt(gamma * R * T0 * (2.0 / (gamma + 1.0)))
    u_sauer, v_sauer = sauer_transonic_throat_profile(
        th["r"], th["r_t"], a_star, g_th, Rc_ratio=th["Rc_ratio"]
    )
    if viscous:
        eta_t = th["r"] / torch.clamp(th["r_t"], min=1e-4)
        bl_taper = torch.clamp(1.0 - eta_t**16, min=0.0, max=1.0)
        u_target = u_sauer * bl_taper
        v_target = v_sauer * bl_taper
    else:
        u_target = u_sauer
        v_target = v_sauer

    # Isentropic p_t(r), rho_t(r) matching local velocity magnitude (u_sauer, v_sauer)
    cp_const = g_th * R / (g_th - 1.0)
    V2_th = u_sauer**2 + v_sauer**2
    T_ratio_th = torch.clamp(1.0 - V2_th / (2.0 * cp_const * t0_th), min=0.2, max=1.0)
    p_th_target = p0_th * (T_ratio_th ** (g_th / (g_th - 1.0)))
    rho_th_target = rho0_th * (T_ratio_th ** (1.0 / (g_th - 1.0)))
    a0_th = torch.sqrt(g_th * R * t0_th) if univ else a0

    loss_throat = (
        ((torch.log(p_t) - torch.log(p_th_target))).pow(2).mean()
        + ((torch.log(rho_t) - torch.log(rho_th_target))).pow(2).mean()
        + ((u_t - u_target) / a0_th).pow(2).mean()
        + ((v_t - v_target) / a0_th).pow(2).mean()
    )

    # 5. Outlet supersonic branch selector + 1D isentropic exit-plane anchoring
    loss_outlet = torch.tensor(0.0, device=u_t.device)
    loss_exit_1d = torch.tensor(0.0, device=u_t.device)
    if "outlet" in bcs:
        out = bcs["outlet"]
        rho_o, u_o, v_o, p_o = _m_call(out, out["x"], out["r"])
        T_o = p_o / (rho_o * R)
        g_o = gamma_of_T(T_o, R=R, gamma_ref=gamma, T_ref=T0) if viscous else (out["gamma"] if univ else gamma)
        a_o = torch.sqrt(g_o * p_o / rho_o)
        mach_o = torch.sqrt(u_o**2 + v_o**2) / a_o
        a0_o = torch.sqrt(g_o * R * out["T0"]) if univ else a0
        loss_outlet = torch.relu(1.05 - mach_o).pow(2).mean() + torch.relu(-u_o / a0_o).pow(2).mean()

        if not viscous:
            eps_o = out["epsilon"]
            p0_o = out["P0"] if univ else P0
            g_o_t = g_o if isinstance(g_o, torch.Tensor) else torch.full_like(eps_o, float(g_o))
            m_e = 1.0 + 0.5 * torch.sqrt(torch.clamp(eps_o - 1.0, min=1e-3))
            gp1 = g_o_t + 1.0
            gm1 = g_o_t - 1.0
            exp_m = gp1 / (2.0 * gm1)
            for _ in range(8):
                term = (2.0 / gp1) * (1.0 + 0.5 * gm1 * m_e * m_e)
                f_m = (term ** exp_m) / m_e - eps_o
                df_m = (term ** exp_m) * (gm1 * m_e / (1.0 + 0.5 * gm1 * m_e * m_e) * exp_m / m_e - 1.0 / (m_e * m_e))
                m_e = torch.clamp(m_e - f_m / (df_m + 1e-8), min=1.01, max=12.0)
            p_e_1d = p0_o * (1.0 + 0.5 * gm1 * m_e * m_e) ** (-g_o_t / gm1)
            t0_o = out["T0"] if univ else T0
            t_e_1d = t0_o / (1.0 + 0.5 * gm1 * m_e * m_e)
            rho_e_1d = p_e_1d / (R * t_e_1d)
            u_e_1d = m_e * torch.sqrt(g_o_t * R * t_e_1d)
            loss_exit_1d = (
                ((mach_o - m_e) / m_e).pow(2).mean()
                + (torch.log(torch.clamp(p_o, min=1.0)) - torch.log(torch.clamp(p_e_1d, min=1.0))).pow(2).mean()
                + ((rho_o - rho_e_1d) / rho_e_1d).pow(2).mean()
                + ((u_o - u_e_1d) / u_e_1d).pow(2).mean()
            )

    # 5b. Integral cross-sectional mass-flow conservation: mdot(x) == mdot_throat across [0.10L, L]
    n_sl = min(32, len(th["r_t"]))
    n_rad = 24
    eta_grid = torch.linspace(0.0, 1.0, n_rad, device=u_t.device)
    rt_s = th["r_t"][:n_sl, None].expand(n_sl, n_rad)
    eps_s = th["epsilon"][:n_sl, None].expand(n_sl, n_rad)
    tn_s = th["theta_n"][:n_sl, None].expand(n_sl, n_rad)
    te_s = th["theta_e"][:n_sl, None].expand(n_sl, n_rad)
    lf_s = th["length_frac"][:n_sl, None].expand(n_sl, n_rad)
    rc_s = th["Rc_ratio"][:n_sl, None].expand(n_sl, n_rad)

    # Exact target throat mass flow integrated over r in [0, r_t]
    r_th_grid = eta_grid[None, :] * rt_s
    a_star_g = a_star[:n_sl, None] if isinstance(a_star, torch.Tensor) else a_star
    p0_g = th["P0"][:n_sl, None].expand(n_sl, n_rad) if univ else None
    t0_g = th["T0"][:n_sl, None].expand(n_sl, n_rad) if univ else None
    g_g = th["gamma"][:n_sl, None].expand(n_sl, n_rad) if univ else gamma
    cp_g = g_g * R / (g_g - 1.0)
    rho0_g = (p0_g / (R * t0_g)) if univ else rho0
    u_s_g, v_s_g = sauer_transonic_throat_profile(r_th_grid, rt_s, a_star_g, g_g, Rc_ratio=rc_s)
    T_r_g = torch.clamp(1.0 - (u_s_g**2 + v_s_g**2) / (2.0 * cp_g * (t0_g if univ else T0)), min=0.2, max=1.0)
    rho_th_g = rho0_g * (T_r_g ** (1.0 / (g_g - 1.0)))
    u_th_g = u_s_g * torch.clamp(1.0 - eta_grid[None, :] ** 16, min=0.0, max=1.0) if viscous else u_s_g
    mdot_target = torch.clamp(
        torch.trapezoid(2.0 * torch.pi * r_th_grid * rho_th_g * u_th_g, r_th_grid, dim=-1),
        min=1e-6,
    )

    L_s = rao_bell_length(rt_s[:, 0], eps_s[:, 0], lf_s[:, 0])
    s_ax = torch.linspace(0.10, 1.0, n_sl, device=u_t.device)
    x_sl = (s_ax * L_s)[:, None].expand(n_sl, n_rad)
    rw_sl, _, _ = rao_bell_wall_radius(
        x_sl[:, 0], rt_s[:, 0], eps_s[:, 0], tn_s[:, 0], te_s[:, 0],
        length_frac=lf_s[:, 0], Rc_ratio=rc_s[:, 0],
    )
    r_sl = eta_grid[None, :] * rw_sl[:, None]
    if univ:
        rho_sl, u_sl, v_sl, p_sl = model(x_sl, r_sl, rt_s, eps_s, tn_s, te_s, lf_s, rc_s, p0_g, t0_g, g_g)
    else:
        rho_sl, u_sl, v_sl, p_sl = model(x_sl, r_sl, rt_s, eps_s, tn_s, te_s, lf_s, rc_s)
    mdot_sl = torch.trapezoid(2.0 * torch.pi * r_sl * rho_sl * u_sl, r_sl, dim=-1)
    loss_mdot = ((mdot_sl - mdot_target) / mdot_target).pow(2).mean()

    # 5c. Quasi-1D isentropic anchoring across [0.10L, L] (prevents downstream expansion drift)
    loss_1d_anchor = torch.tensor(0.0, device=u_t.device)
    if not viscous:
        eps_sl = torch.clamp((rw_sl[:, None] / rt_s) ** 2, min=1.01)
        g_sl = g_g if isinstance(g_g, torch.Tensor) else torch.full_like(eps_sl, float(g_g))
        p0_sl = p0_g if univ else torch.full_like(eps_sl, float(P0))
        t0_sl = t0_g if univ else torch.full_like(eps_sl, float(T0))
        m_1d = 1.0 + 0.5 * torch.sqrt(torch.clamp(eps_sl - 1.0, min=1e-3))
        gp1_s = g_sl + 1.0
        gm1_s = g_sl - 1.0
        exp_s = gp1_s / (2.0 * gm1_s)
        for _ in range(8):
            term_s = (2.0 / gp1_s) * (1.0 + 0.5 * gm1_s * m_1d * m_1d)
            f_s = (term_s ** exp_s) / m_1d - eps_sl
            df_s = (term_s ** exp_s) * (gm1_s * m_1d / (1.0 + 0.5 * gm1_s * m_1d * m_1d) * exp_s / m_1d - 1.0 / (m_1d * m_1d))
            m_1d = torch.clamp(m_1d - f_s / (df_s + 1e-8), min=1.01, max=12.0)
        p_1d = p0_sl * (1.0 + 0.5 * gm1_s * m_1d * m_1d) ** (-g_sl / gm1_s)
        t_1d = t0_sl / (1.0 + 0.5 * gm1_s * m_1d * m_1d)
        rho_1d = p_1d / (R * t_1d)
        u_1d = m_1d * torch.sqrt(g_sl * R * t_1d)
        a_sl = torch.sqrt(g_sl * p_sl / rho_sl)
        mach_sl = torch.sqrt(u_sl**2 + v_sl**2) / a_sl
        loss_1d_anchor = (
            ((mach_sl - m_1d) / m_1d).pow(2).mean()
            + (torch.log(torch.clamp(p_sl, min=1.0)) - torch.log(torch.clamp(p_1d, min=1.0))).pow(2).mean()
            + ((rho_sl - rho_1d) / rho_1d).pow(2).mean()
            + ((u_sl - u_1d) / u_1d).pow(2).mean()
        )

    # 6. Optional sparse data anchoring loss
    loss_data = torch.tensor(0.0, device=u_t.device)
    if univ:
        rho_d, u_d, _, p_d = model(
            data_batch["x"], data_batch["r"],
            data_batch["r_t"], data_batch["epsilon"], data_batch["theta_n"], data_batch["theta_e"],
            data_batch.get("length_frac"), data_batch.get("Rc_ratio"),
            data_batch.get("P0"), data_batch.get("T0"), data_batch.get("gamma"),
        )
    elif data_batch is not None:
        rho_d, u_d, _, p_d = model(
            data_batch["x"], data_batch["r"],
            data_batch["r_t"], data_batch["epsilon"], data_batch["theta_n"], data_batch["theta_e"],
            data_batch.get("length_frac"), data_batch.get("Rc_ratio"),
        )
        loss_data = (
            (torch.log(rho_d) - torch.log(data_batch["rho"])).pow(2).mean()
            + ((u_d - data_batch["u"]) / a0).pow(2).mean()
            + (torch.log(p_d) - torch.log(data_batch["p"])).pow(2).mean()
        )

    w_wall = 6.0
    total = (
        loss_pde
        + 1.0 * loss_ent
        + w_wall * loss_wall
        + 1.0 * loss_axis
        + 50.0 * loss_throat
        + 25.0 * loss_outlet
        + 2000.0 * loss_exit_1d
        + 1000.0 * loss_1d_anchor
        + 500.0 * loss_mdot
        + 25.0 * loss_data
    )
    metrics = {
        "total": float(total.item()),
        "pde": float(loss_pde.item()),
        "wall": float(loss_wall.item()),
        "axis": float(loss_axis.item()),
        "throat": float(loss_throat.item()),
        "outlet": float(loss_outlet.item()),
        "mdot": float(loss_mdot.item()),
        "data": float(loss_data.item()),
    }
    return total, metrics


def train_pinn(
    model: nn.Module,
    bounds: dict[str, list[float]],
    gas_cfg: dict[str, float],
    adam_epochs: int = 3000,
    adam_lr: float = 1e-3,
    lbfgs_max_iter: int = 500,
    n_collocation: int = 4096,
    n_boundary: int = 512,
    viscous: bool = True,
    data_batch: dict[str, torch.Tensor] | None = None,
    device: torch.device | None = None,
    seed: int = 42,
    rad_interval: int = 250,
    checkpoint_path: str | Path | None = None,
    checkpoint_interval: int = 250,
    log_interval: int = 100,
) -> list[dict[str, float]]:
    """Run Stage 1 (Adam with RAD + smooth c_art schedule) followed by Stage 2 (L-BFGS)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if data_batch is not None:
        data_batch = {k: v.to(device) for k, v in data_batch.items()}
    history: list[dict[str, float]] = []
    ckpt_p = Path(checkpoint_path) if checkpoint_path is not None else None
    t0 = time.perf_counter()

    def _atomic_save(tag: str) -> None:
        if ckpt_p is None:
            return
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = ckpt_p.with_suffix(ckpt_p.suffix + ".tmp")
        torch.save(model.state_dict(), tmp_p)
        tmp_p.replace(ckpt_p)
        print(f"  -> Saved checkpoint ({tag}) to {ckpt_p}", flush=True)

    gamma = float(gas_cfg["gamma"])
    P0 = float(gas_cfg["P0"])
    T0 = float(gas_cfg["T0"])
    R = float(gas_cfg["R"])
    rho0 = P0 / (R * T0)
    a0 = math.sqrt(gamma * R * T0)

    def _rad_residual_fn(pool: dict[str, torch.Tensor]) -> torch.Tensor:
        rho, u, v, p = model(
            pool["x"], pool["r"], pool["r_t"], pool["epsilon"],
            pool["theta_n"], pool["theta_e"], pool["length_frac"], pool["Rc_ratio"],
        )
        L_p = rao_bell_length(pool["r_t"], pool["epsilon"], pool["length_frac"])
        res_m, res_x, res_r, res_e = euler_2d_axisymmetric_residuals(
            pool["x"], pool["r"], rho, u, v, p, gamma=gamma
        )
        s_m = rho0 * a0 * torch.clamp(pool["r_t"] / L_p, min=1e-3)
        s_mom = P0 / torch.clamp(L_p, min=1e-4)
        s_e = rho0 * (a0**3) * torch.clamp(pool["r_t"] / L_p, min=1e-3)
        return (
            (res_m / s_m).pow(2)
            + (res_x / s_mom).pow(2)
            + (res_r / s_mom).pow(2)
            + (res_e / s_e).pow(2)
        ).sqrt()

    # Stage 1: Adam with RAD resampling, cosine LR decay, & smooth c_art continuation (0.02 -> 0.002)
    opt_adam = torch.optim.Adam(model.parameters(), lr=adam_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_adam, T_max=max(1, adam_epochs), eta_min=0.1 * adam_lr
    )
    univ_gas = (not viscous) and (getattr(model, "in_dim", 8) >= 11)
    interior = sample_interior_points(n_collocation, bounds, device, universal_gas=univ_gas)
    c_art_start = 0.005 if viscous else 0.002
    c_art_end = 0.001 if viscous else 1e-6
    for epoch in range(1, adam_epochs + 1):
        frac = (epoch - 1) / max(1, adam_epochs - 1)
        c_art = c_art_start * ((c_art_end / c_art_start) ** frac)
        noslip_w = 0.1 + 0.5 * min(1.0, epoch / max(1, int(0.35 * adam_epochs)))
        if epoch > 1 and rad_interval > 0 and epoch % rad_interval == 0:
            interior = resample_rad(model, n_collocation, bounds, device, residual_fn=_rad_residual_fn, universal_gas=univ_gas)
        elif epoch > 1:
            interior = sample_interior_points(n_collocation, bounds, device, universal_gas=univ_gas)

        bcs = sample_boundary_points(n_boundary, bounds, device, universal_gas=univ_gas)
        opt_adam.zero_grad()
        loss, metrics = compute_pinn_loss(
            model,
            interior,
            bcs,
            **gas_cfg,
            viscous=viscous,
            data_batch=data_batch,
            c_art=c_art,
            noslip_weight=noslip_w,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt_adam.step()
        sched.step()
        if epoch % 250 == 0 or epoch == 1 or epoch == adam_epochs:
            metrics["epoch"] = epoch
            metrics["stage"] = 1
            metrics["c_art"] = c_art
            history.append(metrics)
        if log_interval > 0 and (epoch == 1 or epoch % log_interval == 0 or epoch == adam_epochs):
            print(
                f"[Stage 1] epoch {epoch}/{adam_epochs} | total={metrics['total']:.4f} "
                f"pde={metrics['pde']:.4f} wall={metrics['wall']:.4f} mdot={metrics['mdot']:.4f} "
                f"| elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        if checkpoint_interval > 0 and (epoch % checkpoint_interval == 0 or epoch == adam_epochs):
            _atomic_save(f"epoch {epoch}")

    # Stage 2: L-BFGS fine-tuning on RAD-refined batch at c_art = 0.002
    if lbfgs_max_iter > 0:
        interior = resample_rad(model, n_collocation, bounds, device, residual_fn=_rad_residual_fn, universal_gas=univ_gas)
        bcs = sample_boundary_points(n_boundary, bounds, device, universal_gas=univ_gas)
        opt_lbfgs = torch.optim.LBFGS(
            model.parameters(), max_iter=lbfgs_max_iter, line_search_fn="strong_wolfe"
        )
        lbfgs_evals = [0]

        def closure() -> torch.Tensor:
            opt_lbfgs.zero_grad()
            loss, _ = compute_pinn_loss(
                model, interior, bcs, **gas_cfg, viscous=viscous, data_batch=data_batch, c_art=c_art_end, noslip_weight=0.6
            )
            loss.backward()
            lbfgs_evals[0] += 1
            if lbfgs_evals[0] % 20 == 0:
                print(
                    f"[Stage 2 L-BFGS] eval={lbfgs_evals[0]} | loss={float(loss.item()):.4f} "
                    f"| elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            return loss

        opt_lbfgs.step(closure)
        loss, metrics = compute_pinn_loss(
            model, interior, bcs, **gas_cfg, viscous=viscous, data_batch=data_batch, c_art=c_art_end, noslip_weight=0.6
        )
        metrics["epoch"] = adam_epochs + lbfgs_max_iter
        metrics["stage"] = 2
        metrics["c_art"] = c_art_end
        history.append(metrics)
        _atomic_save("post-LBFGS")

    return history

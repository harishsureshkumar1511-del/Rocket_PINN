"""
2D Axisymmetric Steady Compressible Navier-Stokes Equations
with Shock-Capturing Artificial Viscosity and Exact Variable-Gamma Enthalpy.

Includes:
  - Viscous stress tensor (mu_eff = mu_Sutherland + mu_turb + mu_artificial)
  - Wall-distance Prandtl mixing-length eddy viscosity (l_mix -> 0 at wall)
  - Full axisymmetric strain-rate magnitude (including hoop term v/r)
  - Heat conduction (k_eff * grad(T)) with separate Pr and Pr_t
  - Exact static enthalpy h(T) = int cp(T) dT from gas_properties.py
"""

from __future__ import annotations

import torch

from src.physics.euler import _grad
from src.physics.gas_properties import (
    cp_of_T,
    enthalpy_of_T,
    sutherland_viscosity,
    thermal_conductivity,
)


def navier_stokes_2d_axisymmetric_residuals(
    x: torch.Tensor,
    r: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    R: float = 350.0,
    gamma_ref: float = 1.22,
    T_ref: float = 3200.0,
    c_art: float = 0.02,
    h_scale: torch.Tensor | float | None = None,
    r_w: torch.Tensor | None = None,
    r_t: torch.Tensor | float = 0.04,
    r_eps: float = 1e-6,
    k_turb: torch.Tensor | None = None,
    omega_turb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return (res_mass, res_xmom, res_rmom, res_energy) for 2D axisymmetric
    viscous compressible flow with shock-capturing artificial viscosity.
    """
    r_safe = torch.clamp(r, min=r_eps)
    T = p / (rho * R)
    cp = cp_of_T(T, R=R, gamma_ref=gamma_ref, T_ref=T_ref)
    h_static = enthalpy_of_T(T, R=R, gamma_ref=gamma_ref, T_ref=T_ref)

    # First derivatives
    du_dx = _grad(u, x)
    du_dr = _grad(u, r)
    dv_dx = _grad(v, x)
    dv_dr = _grad(v, r)
    dp_dx = _grad(p, x)
    dp_dr = _grad(p, r)
    dT_dx = _grad(T, x)
    dT_dr = _grad(T, r)

    # Continuity
    r_rho_u = r_safe * rho * u
    r_rho_v = r_safe * rho * v
    res_mass = _grad(r_rho_u, x) + _grad(r_rho_v, r)

    # Effective viscosity = physical Sutherland + turbulent eddy + artificial
    div_u = du_dx + dv_dr + v / r_safe
    mu_phys = sutherland_viscosity(T)
    if k_turb is not None and omega_turb is not None:
        mu_turb = rho * torch.clamp(k_turb, min=0.0) / torch.clamp(omega_turb, min=1e-3)
    else:
        # Wall-distance mixing length confined to boundary layer (core remains low-dissipation)
        if r_w is not None:
            y_wall = torch.clamp(r_w - r_safe, min=0.0)
            bl_decay = torch.exp(-((y_wall / torch.clamp(0.03 * r_w, min=1e-4)) ** 2))
            l_mix = torch.minimum(0.41 * y_wall, 0.005 * r_w) * bl_decay
        else:
            l_mix = 0.005 * r_t * torch.ones_like(r_safe)
        strain_mag = torch.sqrt(
            2.0 * (du_dx**2 + dv_dr**2 + (v / r_safe) ** 2) + (du_dr + dv_dx) ** 2 + 1e-8
        )
        mu_turb = rho * (l_mix**2) * strain_mag

    h_eff = h_scale if h_scale is not None else 0.05 * r_t
    mu_art = c_art * rho * (h_eff**2) * torch.relu(-div_u)
    mu_eff = mu_phys + mu_turb + mu_art
    k_eff = thermal_conductivity(mu_phys, cp, mu_turb=mu_turb + mu_art, Pr=0.72, Pr_t=0.85)

    # Axisymmetric viscous stresses (Stokes hypothesis)
    tau_xx = 2.0 * mu_eff * (du_dx - div_u / 3.0)
    tau_rr = 2.0 * mu_eff * (dv_dr - div_u / 3.0)
    tau_tt = 2.0 * mu_eff * (v / r_safe - div_u / 3.0)
    tau_xr = mu_eff * (du_dr + dv_dx)

    # Momentum equations with viscous stress divergence
    visc_x = _grad(r_safe * tau_xx, x) / r_safe + _grad(r_safe * tau_xr, r) / r_safe
    visc_r = _grad(r_safe * tau_xr, x) / r_safe + _grad(r_safe * tau_rr, r) / r_safe - tau_tt / r_safe

    res_xmom = rho * (u * du_dx + v * du_dr) + dp_dx - visc_x
    res_rmom = rho * (u * dv_dx + v * dv_dr) + dp_dr - visc_r

    # Energy equation with thermodynamically exact total enthalpy H = h(T) + 0.5*|V|^2
    H = h_static + 0.5 * (u**2 + v**2)
    qx = -k_eff * dT_dx
    qr = -k_eff * dT_dr
    work_x = u * tau_xx + v * tau_xr - qx
    work_r = u * tau_xr + v * tau_rr - qr

    res_energy = (
        _grad(r_rho_u * H - r_safe * work_x, x)
        + _grad(r_rho_v * H - r_safe * work_r, r)
    )
    return res_mass, res_xmom, res_rmom, res_energy

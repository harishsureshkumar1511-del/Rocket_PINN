"""
2D Axisymmetric Steady Compressible Euler Equations for Rocket Nozzles.

Computes PDE residuals using PyTorch autograd with respect to (x, r):
  1. Continuity:  d(r * rho * u)/dx + d(r * rho * v)/dr = 0
  2. x-Momentum:  rho * (u * du/dx + v * du/dr) + dp/dx = 0
  3. r-Momentum:  rho * (u * dv/dx + v * dv/dr) + dp/dr = 0
  4. Energy:      d(r * rho * u * H)/dx + d(r * rho * v * H)/dr = 0
where H = gamma / (gamma - 1) * (p / rho) + 0.5 * (u^2 + v^2) is total enthalpy.
"""

from __future__ import annotations

import torch


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute dy/dx with create_graph=True for higher-order PINN training."""
    if not y.requires_grad:
        return torch.zeros_like(x)
    g = torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    return g if g is not None else torch.zeros_like(x)


def euler_2d_axisymmetric_residuals(
    x: torch.Tensor,
    r: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    gamma: float = 1.22,
    r_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return (res_mass, res_xmom, res_rmom, res_energy) for 2D axisymmetric Euler flow.
    """
    r_safe = torch.clamp(r, min=r_eps)

    # Mass fluxes
    r_rho_u = r_safe * rho * u
    r_rho_v = r_safe * rho * v
    res_mass = _grad(r_rho_u, x) + _grad(r_rho_v, r)

    # Momentum equations
    du_dx = _grad(u, x)
    du_dr = _grad(u, r)
    dv_dx = _grad(v, x)
    dv_dr = _grad(v, r)
    dp_dx = _grad(p, x)
    dp_dr = _grad(p, r)

    res_xmom = rho * (u * du_dx + v * du_dr) + dp_dx
    res_rmom = rho * (u * dv_dx + v * dv_dr) + dp_dr

    # Total enthalpy H = cp * T + 0.5 * |V|^2 = gamma/(gamma-1) * p/rho + 0.5*(u^2+v^2)
    H = (gamma / (gamma - 1.0)) * (p / rho) + 0.5 * (u**2 + v**2)
    res_energy = _grad(r_rho_u * H, x) + _grad(r_rho_v * H, r)

    return res_mass, res_xmom, res_rmom, res_energy


def weak_entropy_admissibility_loss(
    x: torch.Tensor,
    r: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    gamma: float = 1.22,
    r_eps: float = 1e-6,
    scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """
    Weak-Entropy PINN (WEPINN, Gao et al. 2026) entropy admissibility penalty:
    Enforces d(r * rho * u * s)/dx + d(r * rho * v * s)/dr >= 0 across shocks,
    where s = ln(p / rho^gamma) is normalized specific entropy.
    """
    r_safe = torch.clamp(r, min=r_eps)
    s = torch.log(torch.clamp(p, min=1.0)) - gamma * torch.log(torch.clamp(rho, min=1e-6))
    ent_div = _grad(r_safe * rho * u * s, x) + _grad(r_safe * rho * v * s, r)
    return torch.relu(-ent_div / scale).pow(2).mean()

"""
Differentiable Parabolic Bell (Rao) Nozzle Geometry.

Parameterizes a Rao-style Thrust-Optimized Parabolic (TOP) bell nozzle contour
using up to 6 design variables:
  - r_t: throat radius [m]
  - epsilon: expansion ratio (A_e / A_t)
  - theta_n_deg: initial divergence angle at inflection point N [deg]
  - theta_e_deg: exit wall angle at E [deg]
  - length_frac: bell length fraction relative to a 15-deg conical nozzle
  - Rc_ratio: throat curvature parameter (downstream circular arc Rd = 0.382 * r_t * (Rc_ratio / 1.5))

The contour joins a downstream circular throat arc (x in [0, x_N]) with
zero slope at x = 0 to a C^1-continuous quadratic Bezier parabola (x in [x_N, L]).
All operations are pure PyTorch so gradients flow cleanly through the contour.
"""

from __future__ import annotations

import math
import torch


def rao_bell_length(
    r_t: torch.Tensor,
    epsilon: torch.Tensor,
    length_frac: torch.Tensor | float = 0.80,
) -> torch.Tensor:
    """Compute bell nozzle length as a fraction of a 15-deg conical nozzle."""
    tan_15 = math.tan(math.radians(15.0))
    r_e = r_t * torch.sqrt(epsilon)
    return length_frac * (r_e - r_t) / tan_15


def rao_bell_wall_radius(
    x: torch.Tensor,
    r_t: torch.Tensor,
    epsilon: torch.Tensor,
    theta_n_deg: torch.Tensor,
    theta_e_deg: torch.Tensor,
    length_frac: torch.Tensor | float = 0.80,
    Rc_ratio: torch.Tensor | float = 1.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluate wall radius r_w(x) and outward unit normal (nx, nr) on x in [0, L]
    for a true Rao circular-arc + quadratic Bezier parabolic bell nozzle.
    """
    L = rao_bell_length(r_t, epsilon, length_frac)
    r_e = r_t * torch.sqrt(epsilon)

    tn = torch.deg2rad(theta_n_deg)
    te = torch.deg2rad(theta_e_deg)

    # Downstream circular throat arc radius scaled from Rao's 0.382*r_t nominal at Rc_ratio=1.5
    Rd = 0.382 * r_t * (Rc_ratio / 1.5)
    # Smoothly cap Rd if an extreme geometry has very short L or small (r_e - r_t)
    sin_tn = torch.sin(tn)
    one_m_cos = 1.0 - torch.cos(tn)
    Rd_max_x = 0.45 * L / torch.clamp(sin_tn, min=1e-4)
    Rd_max_r = 0.45 * (r_e - r_t) / torch.clamp(one_m_cos, min=1e-4)
    Rd = torch.minimum(Rd, torch.minimum(Rd_max_x, Rd_max_r))

    # Inflection point N where circular arc meets parabola at angle theta_n
    xN = Rd * sin_tn
    rN = r_t + Rd * one_m_cos

    # Bezier control point Q from tangent intersection (guarded against theta_n == theta_e)
    m1 = torch.tan(tn)
    m2 = torch.tan(te)
    dm = m1 - m2
    safe_dm = torch.where(dm.abs() < 1e-4, torch.sign(dm + 1e-9) * 1e-4, dm)
    Qx_raw = (r_e - rN + m1 * xN - m2 * L) / safe_dm

    span_x = torch.clamp(L - xN, min=1e-6)
    Qx = torch.clamp(Qx_raw, min=xN + 0.05 * span_x, max=L - 0.05 * span_x)
    Qy = torch.clamp(rN + m1 * (Qx - xN), min=rN, max=r_e)

    # Branch 1: Circular throat arc on 0 <= x <= xN
    x_arc = torch.minimum(torch.clamp(x, min=0.0), xN - 1e-9)
    under_sqrt = torch.clamp(Rd**2 - x_arc**2, min=1e-12 * Rd**2)
    sqrt_arc = torch.sqrt(under_sqrt)
    r_arc = r_t + Rd - sqrt_arc
    dr_arc = x_arc / sqrt_arc

    # Branch 2: Quadratic Bezier parabola on xN < x <= L
    # Solve x(t) = (1-t)^2*xN + 2(1-t)t*Qx + t^2*L = x via numerically stable Citardauq formula
    a_coef = xN - 2.0 * Qx + L
    b_coef = 2.0 * (Qx - xN)
    dx_par = torch.minimum(torch.clamp(x - xN, min=0.0), span_x)
    disc = torch.clamp(b_coef**2 + 4.0 * a_coef * dx_par, min=1e-12 * span_x**2)
    t = (2.0 * dx_par) / (b_coef + torch.sqrt(disc))
    t = torch.clamp(t, 0.0, 1.0)

    one_m_t = 1.0 - t
    r_par = one_m_t**2 * rN + 2.0 * one_m_t * t * Qy + t**2 * r_e
    dx_dt = 2.0 * (one_m_t * (Qx - xN) + t * (L - Qx))
    dr_dt = 2.0 * (one_m_t * (Qy - rN) + t * (r_e - Qy))
    dr_par = dr_dt / torch.clamp(dx_dt, min=1e-9)

    in_arc = x <= xN
    r_w = torch.where(in_arc, r_arc, r_par)
    dr_dx = torch.where(in_arc, dr_arc, dr_par)

    norm = torch.sqrt(1.0 + dr_dx**2)
    nx = -dr_dx / norm
    nr = 1.0 / norm
    return r_w, nx, nr


def compute_nozzle_surface_area(
    r_t: torch.Tensor,
    epsilon: torch.Tensor,
    theta_n_deg: torch.Tensor,
    theta_e_deg: torch.Tensor,
    length_frac: torch.Tensor | float = 0.80,
    Rc_ratio: torch.Tensor | float = 1.50,
    n_pts: int = 64,
) -> torch.Tensor:
    """
    Compute bell wall surface area A_wall = int_0^L 2*pi*r_w(x)*sqrt(1+(dr_w/dx)^2) dx
    as a differentiable proxy for nozzle structural mass (Tuttle & Blount 1983).
    """
    L = rao_bell_length(r_t, epsilon, length_frac)
    x = torch.linspace(0.0, 1.0, n_pts, device=r_t.device) * L
    r_w, _, nr = rao_bell_wall_radius(
        x, r_t, epsilon, theta_n_deg, theta_e_deg, length_frac=length_frac, Rc_ratio=Rc_ratio
    )
    integrand = 2.0 * torch.pi * r_w / torch.clamp(nr, min=1e-4)
    return torch.trapezoid(integrand, x)

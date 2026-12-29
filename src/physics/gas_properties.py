"""
Gas-Dynamics & Transport Properties for Rocket Exhaust (SI Units).

Provides:
  - Smooth, thermodynamically consistent cp(T), gamma(T), and exact enthalpy h(T) = int_0^T cp(T') dT'
  - Sutherland's law dynamic viscosity mu(T)
  - Separate laminar and turbulent thermal conductivity k(T)
  - Asymptotic-Preserving (AP-PINN) low-Mach pressure-gradient scaling
"""

from __future__ import annotations

import torch


def cp_of_T(
    T: torch.Tensor,
    R: float = 350.0,
    gamma_ref: float = 1.22,
    T_ref: float = 3200.0,
    cp_slope: float = 0.18,
) -> torch.Tensor:
    """
    Smooth linear temperature-dependent specific heat cp(T) [J/(kg*K)]:
      cp(T) = cp_ref * (1 + cp_slope * (T - T_ref) / T_ref)
    Decreases smoothly as exhaust cools, matching reduced vibrational excitation.
    """
    cp_ref = gamma_ref * R / (gamma_ref - 1.0)
    T_safe = torch.clamp(T, min=200.0, max=6000.0)
    cp = cp_ref * (1.0 + cp_slope * (T_safe - T_ref) / T_ref)
    return torch.clamp(cp, min=1.25 * R)


def gamma_of_T(
    T: torch.Tensor,
    R: float = 350.0,
    gamma_ref: float = 1.22,
    T_ref: float = 3200.0,
    cp_slope: float = 0.18,
) -> torch.Tensor:
    """Thermodynamically consistent gamma(T) = cp(T) / (cp(T) - R)."""
    cp = cp_of_T(T, R=R, gamma_ref=gamma_ref, T_ref=T_ref, cp_slope=cp_slope)
    return cp / (cp - R)


def enthalpy_of_T(
    T: torch.Tensor,
    R: float = 350.0,
    gamma_ref: float = 1.22,
    T_ref: float = 3200.0,
    cp_slope: float = 0.18,
) -> torch.Tensor:
    """
    Exact static enthalpy h(T) = int_0^T cp(T') dT' [J/kg] consistent with cp_of_T,
    avoiding the spurious T * dcp/dT error of h = cp(T) * T.
    """
    cp_ref = gamma_ref * R / (gamma_ref - 1.0)
    T_safe = torch.clamp(T, min=200.0, max=6000.0)
    return cp_ref * ((1.0 - cp_slope) * T_safe + 0.5 * (cp_slope / T_ref) * (T_safe**2))


def sutherland_viscosity(
    T: torch.Tensor,
    mu0: float = 1.716e-5,
    T0: float = 273.15,
    S: float = 110.4,
) -> torch.Tensor:
    """Sutherland's law for dynamic viscosity mu(T) [Pa*s]."""
    T_safe = torch.clamp(T, min=100.0)
    return mu0 * (T_safe / T0) ** 1.5 * (T0 + S) / (T_safe + S)


def thermal_conductivity(
    mu_phys: torch.Tensor,
    cp: torch.Tensor,
    mu_turb: torch.Tensor | float = 0.0,
    Pr: float = 0.72,
    Pr_t: float = 0.85,
) -> torch.Tensor:
    """Effective thermal conductivity k_eff = (mu_phys/Pr + mu_turb/Pr_t) * cp [W/(m*K)]."""
    return (mu_phys / Pr + mu_turb / Pr_t) * cp


def ap_low_mach_pressure_weight(mach: torch.Tensor, m_min: float = 1e-2) -> torch.Tensor:
    """
    Asymptotic-Preserving (AP-PINN) low-Mach pressure-gradient scaling:
    Bounds momentum pressure-gradient weight in [m_min^2, 1.0] to prevent
    acoustic stiffness without amplifying pressure noise at M << 1.
    """
    return torch.clamp(mach**2, min=m_min**2, max=1.0)

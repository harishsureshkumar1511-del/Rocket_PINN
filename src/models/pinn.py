"""
Conditioned Physics-Informed Neural Network (PINN) for Parabolic Bell Nozzles.

Inputs:
  - Spatial coordinates: (x, r) [m], mapped to boundary-fitted coordinates (x/L, r/r_w(x))
  - Design parameters: (r_t, epsilon, theta_n_deg, theta_e_deg, length_frac, Rc_ratio)

Outputs (physical SI units):
  - rho: density [kg/m^3]       (> 0 via log-space exp parameterization)
  - u:   axial velocity [m/s]
  - v:   radial velocity [m/s]  (hard-enforced v = 0 at r = 0 via r / r_w factor)
  - p:   static pressure [Pa]   (> 0 via log-space exp parameterization)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from src.physics.geometry import rao_bell_length, rao_bell_wall_radius


DEFAULT_BOUNDS: dict[str, list[float]] = {
    "r_t": [0.004, 0.08],
    "epsilon": [2.0, 40.0],
    "theta_n_deg": [20.0, 40.0],
    "theta_e_deg": [5.0, 15.0],
    "length_frac": [0.75, 0.90],
    "Rc_ratio": [0.625, 2.0],
    "P0": [0.5e6, 16.0e6],
    "T0": [300.0, 3800.0],
    "gamma": [1.15, 1.41],
}

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


class NozzlePINN(nn.Module):
    """Smooth MLP conditioned on boundary-fitted coordinates and 6 Rao bell design variables."""

    def __init__(
        self,
        hidden_dim: int = 128,
        hidden_layers: int = 5,
        P0: float = 5.0e6,
        T0: float = 3200.0,
        gamma: float = 1.22,
        R: float = 350.0,
        activation: str = "tanh",
        bounds: dict[str, list[float]] | None = None,
        in_dim: int = 8,
        residual_1d: bool = False,
    ) -> None:
        super().__init__()
        self.P0 = float(P0)
        self.T0 = float(T0)
        self.gamma = float(gamma)
        self.R = float(R)
        self.in_dim = int(in_dim)
        self.residual_1d = bool(residual_1d)
        self.rho0 = self.P0 / (self.R * self.T0)
        self.a0 = math.sqrt(self.gamma * self.R * self.T0)
        self.bounds = {**DEFAULT_BOUNDS, **(bounds or {})}

        act_cls = _ACTIVATIONS.get(activation.lower(), nn.Tanh)
        layers: list[nn.Module] = [nn.Linear(self.in_dim, hidden_dim), act_cls()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_cls()])
        layers.append(nn.Linear(hidden_dim, 4))
        self.net = nn.Sequential(*layers)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def _norm_param(self, val: torch.Tensor, key: str) -> torch.Tensor:
        lo, hi = self.bounds[key]
        mid = 0.5 * (lo + hi)
        half = max(0.5 * (hi - lo), 1e-6)
        return (val - mid) / half

    def _normalize_inputs(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        r_t: torch.Tensor,
        epsilon: torch.Tensor,
        theta_n_deg: torch.Tensor,
        theta_e_deg: torch.Tensor,
        length_frac: torch.Tensor | None = None,
        Rc_ratio: torch.Tensor | None = None,
        P0: torch.Tensor | None = None,
        T0: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lf = length_frac if length_frac is not None else torch.full_like(r_t, 0.80)
        rc = Rc_ratio if Rc_ratio is not None else torch.full_like(r_t, 1.50)
        p0_t = P0 if P0 is not None else torch.full_like(r_t, self.P0)
        t0_t = T0 if T0 is not None else torch.full_like(r_t, self.T0)
        g_t = gamma if gamma is not None else torch.full_like(r_t, self.gamma)

        L = rao_bell_length(r_t, epsilon, lf)
        r_w, _, _ = rao_bell_wall_radius(
            x, r_t, epsilon, theta_n_deg, theta_e_deg, length_frac=lf, Rc_ratio=rc
        )

        x_frac = x / torch.clamp(L, min=1e-5)
        r_frac = r / torch.clamp(r_w, min=1e-5)
        x_norm = 2.0 * x_frac - 1.0
        r_norm = 2.0 * r_frac - 1.0

        rt_norm = self._norm_param(r_t, "r_t")
        eps_norm = self._norm_param(epsilon, "epsilon")
        tn_norm = self._norm_param(theta_n_deg, "theta_n_deg")
        te_norm = self._norm_param(theta_e_deg, "theta_e_deg")
        lf_norm = self._norm_param(lf, "length_frac")
        rc_norm = self._norm_param(rc, "Rc_ratio")

        feats = [x_norm, r_norm, rt_norm, eps_norm, tn_norm, te_norm, lf_norm, rc_norm]
        if self.in_dim == 9:
            # Smooth exponential boundary-layer coordinate (~0 in core, 1 at wall r=r_w)
            bl_feat = torch.exp(torch.clamp((r_frac - 1.0) / 0.03, max=0.0))
            feats.append(bl_feat)
        elif self.in_dim >= 11:
            feats.extend([
                self._norm_param(p0_t, "P0"),
                self._norm_param(t0_t, "T0"),
                self._norm_param(g_t, "gamma"),
            ])
        inp = torch.stack(feats, dim=-1)
        return inp, r_frac, r_w, p0_t, t0_t, g_t

    def load_warm_start(self, sd: dict[str, torch.Tensor]) -> None:
        """Load weights from an 8-input, 9-input, or 11-input checkpoint into this model."""
        src_in = int(sd["net.0.weight"].shape[1])
        if src_in == self.in_dim:
            self.load_state_dict(sd)
            return
        if src_in == 8 and self.in_dim in (9, 11):
            new_sd = {k: v.clone() for k, v in sd.items()}
            w0 = torch.zeros_like(self.net[0].weight)
            w0[:, :8] = sd["net.0.weight"]
            new_sd["net.0.weight"] = w0
            self.load_state_dict(new_sd)
            return
        raise ValueError(f"Incompatible input dimensions: checkpoint={src_in}, model={self.in_dim}")

    def forward(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        r_t: torch.Tensor,
        epsilon: torch.Tensor,
        theta_n_deg: torch.Tensor,
        theta_e_deg: torch.Tensor,
        length_frac: torch.Tensor | None = None,
        Rc_ratio: torch.Tensor | None = None,
        P0: torch.Tensor | None = None,
        T0: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inp, r_frac, r_w, p0_t, t0_t, g_t = self._normalize_inputs(
            x, r, r_t, epsilon, theta_n_deg, theta_e_deg, length_frac, Rc_ratio, P0, T0, gamma
        )
        raw = self.net(inp)

        if self.in_dim >= 11:
            rho_ref = p0_t / (self.R * t0_t)
            a_ref = torch.sqrt(g_t * self.R * t0_t)
            p_ref = p0_t
        else:
            rho_ref = self.rho0
            a_ref = self.a0
            p_ref = self.P0

        if self.residual_1d:
            eps_loc = torch.clamp((r_w / torch.clamp(r_t, min=1e-5)) ** 2, min=1.001)
            m_1d = 1.0 + 0.5 * torch.sqrt(torch.clamp(eps_loc - 1.0, min=1e-4))
            gp1 = g_t + 1.0
            gm1 = g_t - 1.0
            exp_m = gp1 / (2.0 * gm1)
            for _ in range(8):
                term = (2.0 / gp1) * (1.0 + 0.5 * gm1 * m_1d * m_1d)
                f_m = (term ** exp_m) / m_1d - eps_loc
                df_m = (term ** exp_m) * (gm1 * m_1d / (1.0 + 0.5 * gm1 * m_1d * m_1d) * exp_m / m_1d - 1.0 / (m_1d * m_1d))
                m_1d = torch.clamp(m_1d - f_m / (df_m + 1e-8), min=1.001, max=12.0)
            t_1d = t0_t / (1.0 + 0.5 * gm1 * m_1d * m_1d)
            p_1d = p0_t * (1.0 + 0.5 * gm1 * m_1d * m_1d) ** (-g_t / gm1)
            rho_1d = p_1d / (self.R * t_1d)
            u_1d = m_1d * torch.sqrt(g_t * self.R * t_1d)
            rho = rho_1d * torch.exp(0.03 * torch.tanh(raw[..., 0]))
            u = u_1d * (1.0 + 0.03 * torch.tanh(raw[..., 1]))
            v = r_frac * raw[..., 2] * a_ref
            p = p_1d * torch.exp(0.03 * torch.tanh(raw[..., 3]))
            return rho, u, v, p

        # Log-space positivity for rho and p preserves O(1) relative gradients down to low exit p;
        # hard r_frac factor enforces exact symmetry v(x, 0) = 0 and eliminates 1/r singularity.
        rho = rho_ref * torch.exp(torch.clamp(raw[..., 0], -10.0, 2.0))
        u = raw[..., 1] * a_ref
        v = r_frac * raw[..., 2] * a_ref
        p = p_ref * torch.exp(torch.clamp(raw[..., 3], -12.0, 2.0))
        return rho, u, v, p


def load_nozzle_pinn_from_state_dict(
    sd: dict[str, torch.Tensor],
    gas_cfg: dict[str, float],
    activation: str = "tanh",
    bounds: dict[str, list[float]] | None = None,
) -> NozzlePINN:
    """Instantiate a NozzlePINN matching checkpoint shape (in_dim, hidden_dim, hidden_layers)."""
    h_dim = int(sd["net.0.weight"].shape[0])
    in_dim = int(sd["net.0.weight"].shape[1])
    h_layers = max(1, (len(sd) // 2) - 1)
    model = NozzlePINN(
        **gas_cfg,
        hidden_dim=h_dim,
        hidden_layers=h_layers,
        activation=activation,
        bounds=bounds,
        in_dim=in_dim,
    )
    model.load_state_dict(sd)
    return model

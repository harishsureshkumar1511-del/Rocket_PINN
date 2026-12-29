"""Unit tests for Rao Bell geometry, gas physics, PINN, sampler, trainer, and optimizer."""

import torch
import yaml

from src.data_generator.sampler import (
    generate_rao_bell_quasi1d_batch,
    load_quasi1d_data_batch,
    resample_rad,
    sample_boundary_points,
    sample_interior_points,
)
from src.evaluation.validate import validate_pinn
from src.models.pinn import NozzlePINN, load_nozzle_pinn_from_state_dict
from src.optimization.shape_optimizer import (
    compute_wall_shear_stress,
    evaluate_nozzle_performance,
    optimize_rao_bell,
)
from src.physics.euler import euler_2d_axisymmetric_residuals
from src.physics.gas_properties import cp_of_T, enthalpy_of_T, gamma_of_T
from src.physics.geometry import (
    compute_nozzle_surface_area,
    rao_bell_length,
    rao_bell_wall_radius,
)
from src.physics.navier_stokes import navier_stokes_2d_axisymmetric_residuals
from src.training.trainer import compute_pinn_loss, sauer_transonic_throat_profile, train_pinn


def _load_cfg() -> dict:
    with open("config/nozzle_config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["gas"] = {k: float(v) for k, v in cfg["gas"].items()}
    return cfg


def test_rao_bell_endpoints_normals_and_all_grads():
    r_t = torch.tensor(0.05, requires_grad=True)
    epsilon = torch.tensor(25.0, requires_grad=True)
    theta_n = torch.tensor(30.0, requires_grad=True)
    theta_e = torch.tensor(8.0, requires_grad=True)
    length_frac = torch.tensor(0.82, requires_grad=True)
    Rc_ratio = torch.tensor(1.4, requires_grad=True)

    L = rao_bell_length(r_t, epsilon, length_frac)
    x = torch.stack([torch.tensor(0.0), 0.5 * L, L])
    r_w, nx, nr = rao_bell_wall_radius(
        x, r_t, epsilon, theta_n, theta_e, length_frac=length_frac, Rc_ratio=Rc_ratio
    )

    assert torch.isclose(r_w[0], r_t, atol=1e-6)
    assert torch.isclose(r_w[-1], r_t * torch.sqrt(epsilon), atol=1e-5)
    assert r_w[1] > r_w[0] and r_w[2] > r_w[1]
    assert torch.allclose(nx**2 + nr**2, torch.ones_like(nx), atol=1e-6)

    area = compute_nozzle_surface_area(r_t, epsilon, theta_n, theta_e, length_frac, Rc_ratio)
    (r_w.sum() + area).backward()
    for p in (r_t, epsilon, theta_n, theta_e, length_frac, Rc_ratio):
        assert p.grad is not None and torch.isfinite(p.grad) and p.grad.abs() > 0


def test_rao_bell_theta_n_equals_theta_e_guard():
    r_t = torch.tensor(0.03)
    eps = torch.tensor(12.0)
    tn = torch.tensor(15.0)
    te = torch.tensor(15.0)
    L = rao_bell_length(r_t, eps, 0.80)
    x = torch.linspace(0.0, float(L.item()), 20)
    r_w, nx, nr = rao_bell_wall_radius(x, r_t, eps, tn, te, length_frac=0.80, Rc_ratio=1.5)
    assert torch.isfinite(r_w).all() and torch.isfinite(nx).all() and torch.isfinite(nr).all()


def test_gas_thermodynamic_enthalpy_consistency():
    T = torch.linspace(600.0, 3200.0, 32, requires_grad=True)
    h = enthalpy_of_T(T, R=350.0, gamma_ref=1.22, T_ref=3200.0)
    dh_dT = torch.autograd.grad(h.sum(), T)[0]
    cp = cp_of_T(T, R=350.0, gamma_ref=1.22, T_ref=3200.0)
    g = gamma_of_T(T, R=350.0, gamma_ref=1.22, T_ref=3200.0)
    assert torch.allclose(dh_dT, cp, rtol=1e-5)
    assert (g > 1.15).all() and (g < 1.35).all()


def test_euler_and_navier_stokes_uniform_flow_zero_residuals():
    x = torch.linspace(0.05, 0.5, 16, requires_grad=True)
    r = torch.linspace(0.01, 0.1, 16, requires_grad=True)
    rho = torch.ones_like(x) * 1.2
    u = torch.ones_like(x) * 2000.0
    v = torch.zeros_like(x)
    p = torch.ones_like(x) * 1.0e5

    for fn in (euler_2d_axisymmetric_residuals, navier_stokes_2d_axisymmetric_residuals):
        res_m, res_x, res_r, res_e = fn(x, r, rho, u, v, p)
        assert torch.allclose(res_m, torch.zeros_like(res_m), atol=1e-4)
        assert torch.allclose(res_x, torch.zeros_like(res_x), atol=1e-4)
        assert torch.allclose(res_r, torch.zeros_like(res_r), atol=1e-4)
        assert torch.allclose(res_e, torch.zeros_like(res_e), atol=1e-2)


def test_pinn_forward_axis_symmetry_and_gradients():
    cfg = _load_cfg()
    model = NozzlePINN(**cfg["gas"], bounds=cfg["nozzle_design_bounds"])
    x = torch.linspace(0.0, 0.2, 8, requires_grad=True)
    r = torch.zeros_like(x, requires_grad=True)
    r_t = torch.full_like(x, 0.04, requires_grad=True)
    eps = torch.full_like(x, 20.0, requires_grad=True)
    tn = torch.full_like(x, 28.0, requires_grad=True)
    te = torch.full_like(x, 10.0, requires_grad=True)
    lf = torch.full_like(x, 0.80, requires_grad=True)
    rc = torch.full_like(x, 1.50, requires_grad=True)

    rho, u, v, p = model(x, r, r_t, eps, tn, te, lf, rc)
    assert (rho > 0).all() and (p > 0).all()
    assert torch.allclose(v, torch.zeros_like(v), atol=1e-7)

    (rho.sum() + u.sum() + p.sum()).backward()
    for param in (x, r, r_t, eps, tn, te, lf, rc):
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_sampler_csv_columns_and_rad():
    cfg = _load_cfg()
    batch = load_quasi1d_data_batch(n_samples=64)
    # Verify non-constant real CSV data (not dummy constants!)
    assert batch["x"].std() > 1e-3
    assert batch["epsilon"].std() > 0.1
    assert batch["p"].std() > 1e3
    assert batch["u"].std() > 10.0

    bell_batch = generate_rao_bell_quasi1d_batch(cfg["nozzle_design_bounds"], n_samples=16)
    assert (bell_batch["u"] > 1000.0).all()

    model = NozzlePINN(**cfg["gas"], bounds=cfg["nozzle_design_bounds"])
    rad_pts = resample_rad(model, 32, cfg["nozzle_design_bounds"], torch.device("cpu"))
    assert len(rad_pts["x"]) == 32 and "length_frac" in rad_pts and "Rc_ratio" in rad_pts


def test_trainer_loss_and_sauer_profile():
    cfg = _load_cfg()
    model = NozzlePINN(**cfg["gas"], bounds=cfg["nozzle_design_bounds"])
    interior = sample_interior_points(32, cfg["nozzle_design_bounds"], torch.device("cpu"))
    bcs = sample_boundary_points(16, cfg["nozzle_design_bounds"], torch.device("cpu"))

    u_s, v_s = sauer_transonic_throat_profile(
        bcs["throat"]["r"], bcs["throat"]["r_t"], 1100.0, 1.22, Rc_ratio=bcs["throat"]["Rc_ratio"]
    )
    assert torch.isfinite(u_s).all() and torch.isfinite(v_s).all()

    loss, metrics = compute_pinn_loss(model, interior, bcs, **cfg["gas"], viscous=True)
    assert torch.isfinite(loss) and metrics["total"] > 0
    loss.backward()


def test_optimizer_propagates_lf_and_rc_gradients():
    cfg = _load_cfg()
    model = NozzlePINN(**cfg["gas"], bounds=cfg["nozzle_design_bounds"])
    r_t = torch.tensor(0.04)
    eps = torch.tensor(20.0, requires_grad=True)
    tn = torch.tensor(28.0, requires_grad=True)
    te = torch.tensor(10.0, requires_grad=True)
    lf = torch.tensor(0.80, requires_grad=True)
    rc = torch.tensor(1.50, requires_grad=True)

    perf = evaluate_nozzle_performance(model, r_t, eps, tn, te, length_frac=lf, Rc_ratio=rc, viscous=True)
    tau = compute_wall_shear_stress(model, r_t, eps, tn, te, length_frac=lf, Rc_ratio=rc)
    (perf["isp"] + tau.mean()).backward()
    for p in (eps, tn, te, lf, rc):
        assert p.grad is not None and torch.isfinite(p.grad) and p.grad.abs() > 0

    init = {
        "r_t": 0.04, "epsilon": 18.0, "theta_n_deg": 28.0,
        "theta_e_deg": 10.0, "length_frac": 0.80, "Rc_ratio": 1.50,
    }
    res = optimize_rao_bell(model, init, cfg["nozzle_design_bounds"], p_amb=0.0, steps=3, viscous=True)
    assert "isp_s" in res and "objective" in res and res["sep_penalty"] >= 0.0


def test_validate_2d_exit_and_mass_metrics(tmp_path):
    cfg = _load_cfg()
    assert cfg["model"]["hidden_layers"] == 6 and cfg["model"]["hidden_dim"] == 256
    assert cfg["training"]["n_collocation"] == 8192
    model = NozzlePINN(
        **cfg["gas"],
        hidden_dim=cfg["model"]["hidden_dim"],
        hidden_layers=cfg["model"]["hidden_layers"],
        bounds=cfg["nozzle_design_bounds"],
    )
    metrics = validate_pinn(model, bounds=cfg["nozzle_design_bounds"], out_dir=str(tmp_path), viscous=False)
    for k in ("l2_rho", "l2_u", "l2_p", "mdot_rel_err", "cf_vac_rel_err", "p_exit_rel_err"):
        assert k in metrics and metrics[k] >= 0.0


def test_trainer_periodic_checkpoint_save(tmp_path):
    cfg = _load_cfg()
    model = NozzlePINN(**cfg["gas"], hidden_dim=32, hidden_layers=2, bounds=cfg["nozzle_design_bounds"])
    ckpt = tmp_path / "periodic_test.pt"
    history = train_pinn(
        model,
        cfg["nozzle_design_bounds"],
        cfg["gas"],
        adam_epochs=2,
        lbfgs_max_iter=0,
        n_collocation=32,
        n_boundary=16,
        viscous=False,
        checkpoint_path=ckpt,
        checkpoint_interval=1,
        log_interval=1,
    )
    assert len(history) >= 2 and ckpt.exists()
    assert not ckpt.with_suffix(".pt.tmp").exists()


def test_pinn_bl_feature_and_warm_start():
    cfg = _load_cfg()
    m8 = NozzlePINN(**cfg["gas"], hidden_dim=32, hidden_layers=2, bounds=cfg["nozzle_design_bounds"], in_dim=8)
    m9 = NozzlePINN(**cfg["gas"], hidden_dim=32, hidden_layers=2, bounds=cfg["nozzle_design_bounds"], in_dim=9)
    m9.load_warm_start(m8.state_dict())

    x = torch.linspace(0.01, 0.2, 6, requires_grad=True)
    r = torch.linspace(0.001, 0.04, 6, requires_grad=True)
    rt = torch.full_like(x, 0.04)
    eps = torch.full_like(x, 20.0)
    tn = torch.full_like(x, 28.0)
    te = torch.full_like(x, 10.0)
    with torch.no_grad():
        out8 = m8(x, r, rt, eps, tn, te)
        out9 = m9(x, r, rt, eps, tn, te)
    for a, b in zip(out8, out9):
        assert torch.allclose(a, b, atol=1e-6)
    reloaded = load_nozzle_pinn_from_state_dict(m9.state_dict(), cfg["gas"], bounds=cfg["nozzle_design_bounds"])
    assert reloaded.in_dim == 9


def test_pinn_11d_universal_euler_warm_start_and_loss():
    cfg = _load_cfg()
    m8 = NozzlePINN(**cfg["gas"], hidden_dim=32, hidden_layers=2, bounds=cfg["nozzle_design_bounds"], in_dim=8)
    m11 = NozzlePINN(**cfg["gas"], hidden_dim=32, hidden_layers=2, bounds=cfg["nozzle_design_bounds"], in_dim=11)
    m11.load_warm_start(m8.state_dict())

    interior = sample_interior_points(16, cfg["nozzle_design_bounds"], torch.device("cpu"), universal_gas=True)
    bcs = sample_boundary_points(8, cfg["nozzle_design_bounds"], torch.device("cpu"), universal_gas=True)
    data_b = generate_rao_bell_quasi1d_batch(cfg["nozzle_design_bounds"], n_samples=16, universal_gas=True)
    loss, metrics = compute_pinn_loss(m11, interior, bcs, **cfg["gas"], viscous=False, data_batch=data_b)
    assert torch.isfinite(loss) and metrics["total"] > 0
    loss.backward()

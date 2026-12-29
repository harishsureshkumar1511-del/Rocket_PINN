r"""
Interactive Web UI for the Rao Parabolic Bell Nozzle PINN.

Run from E:\Rocket_PINN (or any directory):
  python scripts/app.py
Then open http://127.0.0.1:8080 in your browser.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data_generator.sampler import _solve_supersonic_mach
from src.models.pinn import NozzlePINN, load_nozzle_pinn_from_state_dict
from src.optimization.shape_optimizer import evaluate_nozzle_performance
from src.physics.gas_properties import gamma_of_T
from src.physics.geometry import (
    compute_nozzle_surface_area,
    rao_bell_length,
    rao_bell_wall_radius,
)

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Rocket_PINN — Rao Bell Nozzle Solver</title>
<style>
  :root {
    --bg: #060911;
    --card: rgba(13, 19, 34, 0.86);
    --border: rgba(56, 189, 248, 0.18);
    --accent: #38bdf8;
    --accent2: #818cf8;
    --text: #e2e8f0;
    --muted: #94a3b8;
  }
  body { font-family: 'Inter', system-ui, sans-serif; background: radial-gradient(circle at top, #0f172a 0%, var(--bg) 70%); color: var(--text); margin: 0; padding: 2rem; min-height: 100vh; overflow-x: hidden; }
  #snow { position: fixed; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 0; }
  .wrap { max-width: 920px; margin: auto; position: relative; z-index: 1; }
  h1 { background: linear-gradient(90deg, var(--accent), var(--accent2)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.25rem; font-weight: 700; }
  p.sub { color: var(--muted); margin-top: 0; }
  .card { background: var(--card); backdrop-filter: blur(12px); border: 1px solid var(--border); border-radius: 14px; padding: 1.5rem; margin-top: 1.25rem; box-shadow: 0 12px 32px rgba(0,0,0,0.45); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; }
  label { display: block; font-size: 0.82rem; color: #cbd5e1; margin-bottom: 0.3rem; }
  input, select { width: 100%; padding: 0.55rem 0.65rem; border-radius: 8px; border: 1px solid #1e293b; background: #070b14; color: #f8fafc; box-sizing: border-box; transition: border-color 0.2s; }
  input:focus, select:focus { outline: none; border-color: var(--accent); }
  button { margin-top: 1.25rem; padding: 0.72rem 1.6rem; border: none; border-radius: 8px; background: linear-gradient(90deg, #0284c7, #6366f1); color: white; font-weight: 600; cursor: pointer; box-shadow: 0 4px 16px rgba(56, 189, 248, 0.25); }
  button:hover { filter: brightness(1.1); }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.9rem; margin-top: 1rem; }
  .metric { background: rgba(7, 11, 20, 0.85); border: 1px solid rgba(148, 163, 184, 0.12); padding: 0.95rem; border-radius: 10px; text-align: center; }
  .metric .val { font-size: 1.35rem; font-weight: 700; color: var(--accent); }
  .metric .lbl { font-size: 0.78rem; color: var(--muted); margin-top: 0.2rem; }
  img { width: 100%; border-radius: 10px; margin-top: 1.1rem; border: 1px solid var(--border); }
</style>
</head>
<body>
<canvas id="snow"></canvas>
<div class="wrap">
  <h1>Rao Parabolic Bell Nozzle — PINN Solver</h1>
  <p class="sub">Enter nozzle contour parameters to evaluate flow field, thrust, I_sp, exit Mach, and surface area.</p>
  <div class="card">
    <div class="grid">
      <div><label>Model Checkpoint</label><select id="ckpt">
        <option value="artifacts/euler_pinn_v3.pt">Inviscid Euler v3 (euler_pinn_v3.pt)</option>
        <option value="artifacts/euler_pinn_v11_11d.pt">Universal 11D Euler v11 (euler_pinn_v11_11d.pt)</option>
        <option value="artifacts/euler_pinn_v12_11d.pt">Universal 11D Euler v12 (euler_pinn_v12_11d.pt)</option>
        <option value="artifacts/euler_pinn_v13_11d.pt">Universal 11D Euler v13 (euler_pinn_v13_11d.pt)</option>
        <option value="artifacts/euler_pinn_v14_11d.pt">Universal 11D Euler v14 (euler_pinn_v14_11d.pt)</option>
        <option value="artifacts/euler_pinn_v15_11d.pt">Universal 11D Euler v15 (euler_pinn_v15_11d.pt)</option>
        <option value="artifacts/euler_pinn_v16_11d.pt">Universal 11D Euler v16 (euler_pinn_v16_11d.pt)</option>
        <option value="artifacts/euler_pinn_v17_11d.pt">Universal 11D Euler v17 (euler_pinn_v17_11d.pt)</option>
        <option value="artifacts/euler_pinn_v18_11d.pt">Universal 11D Euler v18 (euler_pinn_v18_11d.pt)</option>
        <option value="artifacts/euler_pinn_v10_11d.pt">Universal 11D Euler v10 (euler_pinn_v10_11d.pt)</option>
        <option value="artifacts/euler_pinn_v9_11d.pt">Universal 11D Euler v9 (euler_pinn_v9_11d.pt)</option>
        <option value="artifacts/euler_pinn_v8_11d.pt">Universal 11D Euler v8 (euler_pinn_v8_11d.pt)</option>
        <option value="artifacts/euler_pinn_v7_11d.pt">Universal 11D Euler v7 (euler_pinn_v7_11d.pt)</option>
        <option value="artifacts/euler_pinn_v6_11d.pt">Universal 11D Euler v6 (euler_pinn_v6_11d.pt)</option>
        <option value="artifacts/euler_pinn_v5_11d.pt">Universal 11D Euler v5 (euler_pinn_v5_11d.pt)</option>
        <option value="artifacts/euler_pinn_v4_11d.pt">Universal 11D Euler (euler_pinn_v4_11d.pt)</option>
        <option value="artifacts/viscous_pinn_v1.pt">Viscous Navier-Stokes v1 (viscous_pinn_v1.pt)</option>
        <option value="artifacts/ns_pinn_v2.pt">Viscous Navier-Stokes (ns_pinn_v2.pt)</option>
        <option value="artifacts/euler_pinn_v2.pt">Inviscid Euler v2 (euler_pinn_v2.pt)</option>
      </select></div>
      <div><label>Throat Radius r_t [m]</label><input id="rt" type="number" step="0.005" value="0.045"></div>
      <div><label>Expansion Ratio (epsilon)</label><input id="eps" type="number" step="1.0" value="25.0"></div>
      <div><label>Initial Angle theta_n [deg]</label><input id="tn" type="number" step="0.5" value="30.0"></div>
      <div><label>Exit Angle theta_e [deg]</label><input id="te" type="number" step="0.5" value="8.5"></div>
      <div><label>Length Fraction</label><input id="lf" type="number" step="0.01" value="0.80"></div>
      <div><label>Throat Arc Ratio (Rc/r_t)</label><input id="rc" type="number" step="0.05" value="1.50"></div>
      <div><label>Ambient Pressure P_amb [Pa]</label><input id="pamb" type="number" step="500" value="101325"></div>
      <div><label>Chamber P0 [Pa] (Euler)</label><input id="p0" type="number" step="100000" value="5000000"></div>
      <div><label>Chamber T0 [K] (Euler)</label><input id="t0" type="number" step="50" value="3200"></div>
      <div><label>Gamma (Euler)</label><input id="gamma" type="number" step="0.01" value="1.22"></div>
    </div>
    <button onclick="runPINN()">Run PINN</button>
  </div>
  <div class="card" id="out" style="display:none;">
    <div class="metrics">
      <div class="metric"><div class="val" id="m_thrust">-</div><div class="lbl">Thrust [N]</div></div>
      <div class="metric"><div class="val" id="m_isp">-</div><div class="lbl">Specific Impulse [s]</div></div>
      <div class="metric"><div class="val" id="m_mach">-</div><div class="lbl">Exit Mach</div></div>
      <div class="metric"><div class="val" id="m_pexit">-</div><div class="lbl">Exit Pressure [Pa]</div></div>
    </div>
    <div class="metrics">
      <div class="metric"><div class="val" id="m_area">-</div><div class="lbl">Surface Area [m²]</div></div>
      <div class="metric"><div class="val" id="m_pstar">-</div><div class="lbl">Critical p* [MPa]</div></div>
      <div class="metric"><div class="val" id="m_astar">-</div><div class="lbl">Critical a* [m/s]</div></div>
      <div class="metric"><div class="val" id="m_sep">-</div><div class="lbl">Summerfield Margin</div></div>
    </div>
    <div class="metrics">
      <div class="metric"><div class="val" id="m_terr">-</div><div class="lbl">Throat p* Err [%]</div></div>
      <div class="metric"><div class="val" id="m_werr">-</div><div class="lbl">Wall BC Err</div></div>
      <div class="metric"><div class="val" id="m_l2p">-</div><div class="lbl">Bell Q1D L2(p)</div></div>
      <div class="metric"><div class="val" id="m_l2u">-</div><div class="lbl">Bell Q1D L2(u)</div></div>
    </div>
    <img id="plot" alt="Mach Contour">
  </div>
</div>
<script>
async function runPINN() {
  const payload = {
    ckpt: document.getElementById('ckpt').value,
    r_t: parseFloat(document.getElementById('rt').value),
    epsilon: parseFloat(document.getElementById('eps').value),
    theta_n_deg: parseFloat(document.getElementById('tn').value),
    theta_e_deg: parseFloat(document.getElementById('te').value),
    length_frac: parseFloat(document.getElementById('lf').value),
    Rc_ratio: parseFloat(document.getElementById('rc').value),
    p_amb: parseFloat(document.getElementById('pamb').value),
    P0: parseFloat(document.getElementById('p0').value),
    T0: parseFloat(document.getElementById('t0').value),
    gamma: parseFloat(document.getElementById('gamma').value),
  };
  const res = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (data.error) { alert(data.error); return; }
  document.getElementById('out').style.display = 'block';
  document.getElementById('m_thrust').innerText = data.thrust_N.toFixed(1);
  document.getElementById('m_isp').innerText = data.isp_s.toFixed(1);
  document.getElementById('m_mach').innerText = data.mach_exit.toFixed(2);
  document.getElementById('m_pexit').innerText = data.p_exit_Pa.toFixed(1);
  document.getElementById('m_area').innerText = data.surface_area_m2.toFixed(4);
  document.getElementById('m_pstar').innerText = (data.p_star_Pa / 1e6).toFixed(3);
  document.getElementById('m_astar').innerText = data.a_star.toFixed(1);
  document.getElementById('m_sep').innerText = data.summerfield_margin.toFixed(2) + (data.summerfield_margin >= 1 ? ' (OK)' : ' (SEP)');
  document.getElementById('m_terr').innerText = data.throat_p_err_pct.toFixed(2) + '%';
  document.getElementById('m_werr').innerText = data.wall_bc_err.toFixed(4);
  document.getElementById('m_l2p').innerText = data.l2_p.toFixed(4);
  document.getElementById('m_l2u').innerText = data.l2_u.toFixed(4);
  document.getElementById('plot').src = 'data:image/png;base64,' + data.plot_b64;
}
(() => {
  const c = document.getElementById('snow'), ctx = c.getContext('2d');
  let w, h, flakes = [];
  const resize = () => { w = c.width = innerWidth; h = c.height = innerHeight; };
  resize(); addEventListener('resize', resize);
  for (let i = 0; i < 70; i++) flakes.push({ x: Math.random()*w, y: Math.random()*h, r: Math.random()*2+0.8, s: Math.random()*0.8+0.3, d: Math.random()*0.6-0.3 });
  const draw = () => {
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = 'rgba(226, 232, 240, 0.55)';
    ctx.beginPath();
    for (const f of flakes) {
      ctx.moveTo(f.x, f.y); ctx.arc(f.x, f.y, f.r, 0, Math.PI*2);
      f.y += f.s; f.x += f.d;
      if (f.y > h) { f.y = -4; f.x = Math.random()*w; }
    }
    ctx.fill(); requestAnimationFrame(draw);
  };
  draw();
})();
</script>
</body>
</html>
"""

with open(ROOT_DIR / "config" / "nozzle_config.yaml", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)
CFG["gas"] = {k: float(v) for k, v in CFG["gas"].items()}

ALLOWED_CKPTS = {
    "artifacts/ns_pinn_v2.pt",
    "artifacts/euler_pinn_v2.pt",
    "artifacts/euler_pinn_v3.pt",
    "artifacts/euler_pinn_v4_11d.pt",
    "artifacts/euler_pinn_v5_11d.pt",
    "artifacts/euler_pinn_v6_11d.pt",
    "artifacts/euler_pinn_v7_11d.pt",
    "artifacts/euler_pinn_v8_11d.pt",
    "artifacts/euler_pinn_v9_11d.pt",
    "artifacts/euler_pinn_v11_11d.pt",
    "artifacts/euler_pinn_v12_11d.pt",
    "artifacts/euler_pinn_v13_11d.pt",
    "artifacts/euler_pinn_v14_11d.pt",
    "artifacts/euler_pinn_v15_11d.pt",
    "artifacts/euler_pinn_v16_11d.pt",
    "artifacts/euler_pinn_v17_11d.pt",
    "artifacts/euler_pinn_v18_11d.pt",
    "artifacts/euler_pinn_v10_11d.pt",
    "artifacts/viscous_pinn_v1.pt",
}
_MODEL_CACHE: dict[str, tuple[float, NozzlePINN]] = {}


def _get_model(ckpt_rel: str) -> NozzlePINN:
    if ckpt_rel not in ALLOWED_CKPTS:
        raise ValueError(f"Unsupported checkpoint '{ckpt_rel}'. Allowed: {sorted(ALLOWED_CKPTS)}")
    ckpt_path = (ROOT_DIR / ckpt_rel).resolve()
    mtime = ckpt_path.stat().st_mtime
    cached = _MODEL_CACHE.get(ckpt_rel)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = load_nozzle_pinn_from_state_dict(
        sd,
        CFG["gas"],
        activation=CFG["model"].get("activation", "tanh"),
        bounds=CFG["nozzle_design_bounds"],
    )
    if "v16" in ckpt_rel or "v17" in ckpt_rel or "v18" in ckpt_rel:
        model.residual_1d = True
    model.eval()
    _MODEL_CACHE[ckpt_rel] = (mtime, model)
    return model


class PINNHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        status = 200
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            ckpt_rel = str(body["ckpt"])
            is_viscous = "euler" not in ckpt_rel.lower()
            model = _get_model(ckpt_rel)

            rt = torch.tensor(float(body["r_t"]), dtype=torch.float32)
            eps = torch.tensor(float(body["epsilon"]), dtype=torch.float32)
            tn = torch.tensor(float(body["theta_n_deg"]), dtype=torch.float32)
            te = torch.tensor(float(body["theta_e_deg"]), dtype=torch.float32)
            lf = torch.tensor(float(body["length_frac"]), dtype=torch.float32)
            rc = torch.tensor(float(body["Rc_ratio"]), dtype=torch.float32)
            p_amb = float(body.get("p_amb", 101325.0))
            P0 = float(body.get("P0", CFG["gas"]["P0"]))
            T0 = float(body.get("T0", CFG["gas"]["T0"]))
            g = float(body.get("gamma", CFG["gas"]["gamma"]))
            R = float(CFG["gas"]["R"])
            p0_t = torch.tensor(P0, dtype=torch.float32)
            t0_t = torch.tensor(T0, dtype=torch.float32)
            g_t = torch.tensor(g, dtype=torch.float32)

            with torch.no_grad():
                perf = evaluate_nozzle_performance(
                    model, rt, eps, tn, te,
                    length_frac=lf, Rc_ratio=rc, p_amb=p_amb, viscous=is_viscous,
                    P0=P0, T0=T0, gamma=g,
                )
                area = compute_nozzle_surface_area(
                    rt, eps, tn, te, length_frac=lf, Rc_ratio=rc
                )

                rho0 = P0 / (R * T0)
                a0 = float(np.sqrt(g * R * T0))
                p_star = P0 * (2.0 / (g + 1.0)) ** (g / (g - 1.0))
                rho_star = rho0 * (2.0 / (g + 1.0)) ** (1.0 / (g - 1.0))
                a_star = float(np.sqrt(g * p_star / rho_star))

                r_th = torch.linspace(0.0, float(rt.item()), 16)
                x_th = torch.zeros_like(r_th)
                _, _, _, p_th = model(
                    x_th, r_th, rt.expand_as(r_th), eps.expand_as(r_th),
                    tn.expand_as(r_th), te.expand_as(r_th),
                    lf.expand_as(r_th), rc.expand_as(r_th),
                    P0=p0_t.expand_as(r_th), T0=t0_t.expand_as(r_th), gamma=g_t.expand_as(r_th),
                )
                throat_p_err_pct = float((torch.abs(p_th.mean() - p_star) / p_star * 100.0).item())

                L = float(rao_bell_length(rt, eps, lf).item())
                xw = torch.linspace(0.05 * L, 0.95 * L, 24)
                rw, nxw, nrw = rao_bell_wall_radius(
                    xw, rt, eps, tn, te, length_frac=lf, Rc_ratio=rc
                )
                _, uw, vw, _ = model(
                    xw, rw, rt.expand_as(xw), eps.expand_as(xw),
                    tn.expand_as(xw), te.expand_as(xw),
                    lf.expand_as(xw), rc.expand_as(xw),
                    P0=p0_t.expand_as(xw), T0=t0_t.expand_as(xw), gamma=g_t.expand_as(xw),
                )
                if is_viscous:
                    wall_bc_err = float((torch.sqrt(uw**2 + vw**2).max() / a0).item())
                else:
                    wall_bc_err = float((torch.abs(uw * nxw + vw * nrw).max() / a0).item())

                # Exact quasi-1D Rao-bell comparison along the user's selected contour centerline
                xq = torch.linspace(0.02 * L, L, 40)
                rq = torch.zeros_like(xq)
                rw_q, _, _ = rao_bell_wall_radius(
                    xq, rt, eps, tn, te, length_frac=lf, Rc_ratio=rc
                )
                _, u_q, _, p_q = model(
                    xq, rq, rt.expand_as(xq), eps.expand_as(xq),
                    tn.expand_as(xq), te.expand_as(xq),
                    lf.expand_as(xq), rc.expand_as(xq),
                    P0=p0_t.expand_as(xq), T0=t0_t.expand_as(xq), gamma=g_t.expand_as(xq),
                )
                ars = (rw_q / rt).pow(2).numpy()
                mach_q = np.array([_solve_supersonic_mach(float(ar), g) for ar in ars])
                fac = 1.0 + 0.5 * (g - 1.0) * mach_q**2
                p_ref = torch.tensor(P0 * (fac ** (-g / (g - 1.0))), dtype=torch.float32)
                u_ref = torch.tensor(mach_q * np.sqrt(g * R * (T0 / fac)), dtype=torch.float32)
                l2_p = float((torch.norm(p_q - p_ref) / (torch.norm(p_ref) + 1e-8)).item())
                l2_u = float((torch.norm(u_q - u_ref) / (torch.norm(u_ref) + 1e-8)).item())

                xs = torch.linspace(0.0, L, 80)
                X, R_arr, M = [], [], []
                for x_val in xs:
                    rw_s, _, _ = rao_bell_wall_radius(
                        x_val.unsqueeze(0), rt, eps, tn, te, length_frac=lf, Rc_ratio=rc
                    )
                    rs = torch.linspace(0.0, float(rw_s.item()), 30)
                    xv = torch.full_like(rs, float(x_val.item()))
                    rh, uu, vv, pp = model(
                        xv, rs, rt.expand_as(rs), eps.expand_as(rs),
                        tn.expand_as(rs), te.expand_as(rs),
                        lf.expand_as(rs), rc.expand_as(rs),
                        P0=p0_t.expand_as(rs), T0=t0_t.expand_as(rs), gamma=g_t.expand_as(rs),
                    )
                    T_loc = pp / (rh * model.R)
                    g_loc = gamma_of_T(T_loc, R=model.R, gamma_ref=g, T_ref=T0) if is_viscous else g
                    mach = torch.sqrt(uu**2 + vv**2) / torch.sqrt(g_loc * pp / rh)
                    X.append(xv.numpy())
                    R_arr.append(rs.numpy())
                    M.append(mach.numpy())

            fig, ax = plt.subplots(figsize=(8, 3.2))
            cf = ax.contourf(np.array(X), np.array(R_arr), np.array(M), levels=24, cmap="inferno")
            fig.colorbar(cf, ax=ax, label="Mach")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("r [m]")
            ax.set_title(f"Rao Bell Mach Contour (r_t={body['r_t']}, eps={body['epsilon']}, lf={body['length_frac']})")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=130)
            plt.close(fig)
            plot_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            p_exit_val = float(perf["p_exit"].item())
            resp = {
                "thrust_N": float(perf["thrust"].item()),
                "isp_s": float(perf["isp"].item()),
                "p_exit_Pa": p_exit_val,
                "mach_exit": float(perf["mach_exit"].item()),
                "surface_area_m2": float(area.item()),
                "p_star_Pa": float(p_star),
                "rho_star": float(rho_star),
                "a_star": float(a_star),
                "summerfield_margin": p_exit_val / max(0.4 * p_amb, 1.0),
                "throat_p_err_pct": throat_p_err_pct,
                "wall_bc_err": wall_bc_err,
                "l2_p": l2_p,
                "l2_u": l2_u,
                "plot_b64": plot_b64,
            }
        except ValueError as exc:
            status = 400
            resp = {"error": str(exc)}
        except Exception as exc:
            status = 500
            resp = {"error": str(exc)}

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rao Bell PINN Interactive Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    server = HTTPServer((args.host, args.port), PINNHandler)
    print(f"Rao Bell PINN UI running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()

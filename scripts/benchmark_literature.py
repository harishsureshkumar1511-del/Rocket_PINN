"""
Benchmark Universal 11D Euler PINN against 10 existing + 5 independent literature cases.
Usage:
  python scripts/benchmark_literature.py --ckpt artifacts/euler_pinn_v11_11d.pt
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.app import _get_model
from src.data_generator.sampler import _solve_supersonic_mach
from src.optimization.shape_optimizer import evaluate_nozzle_performance


def _1d_ref(c: dict) -> dict:
    g = c["gamma"]
    eps = c["epsilon"]
    P0 = c["P0"]
    T0 = c["T0"]
    R = 287.058
    r_t = c["r_t"]
    p_amb = c["p_amb"]

    Me = _solve_supersonic_mach(eps, g)
    Pe = P0 * (1.0 + 0.5 * (g - 1.0) * Me**2) ** (-g / (g - 1.0))
    Te = T0 / (1.0 + 0.5 * (g - 1.0) * Me**2)
    ae = math.sqrt(g * R * Te)
    Ve = Me * ae

    A_t = math.pi * r_t**2
    A_e = A_t * eps
    mdot = P0 * A_t / math.sqrt(T0) * math.sqrt(g / R) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    F = mdot * Ve + (Pe - p_amb) * A_e
    Isp = F / (mdot * 9.80665)
    return {"F": F, "Isp": Isp, "Me": Me, "Pe": Pe, "mdot": mdot}


INDEPENDENT_CASES = [
    {
        "name": "11. RL10A-3-3A Upper Stage (LOX/LH2)",
        "r_t": 0.062, "epsilon": 40.0, "theta_n_deg": 28.0, "theta_e_deg": 9.0,
        "length_frac": 0.80, "Rc_ratio": 1.5, "P0": 3.27e6, "T0": 3300.0, "gamma": 1.24, "p_amb": 0.0,
    },
    {
        "name": "12. RS-25 SSME Sea-Level Class",
        "r_t": 0.131, "epsilon": 35.0, "theta_n_deg": 30.0, "theta_e_deg": 8.5,
        "length_frac": 0.80, "Rc_ratio": 1.5, "P0": 20.64e6, "T0": 3600.0, "gamma": 1.22, "p_amb": 101325.0,
    },
    {
        "name": "13. Raptor-2 Methalox Class",
        "r_t": 0.115, "epsilon": 34.0, "theta_n_deg": 29.0, "theta_e_deg": 9.5,
        "length_frac": 0.80, "Rc_ratio": 1.5, "P0": 30.0e6, "T0": 3550.0, "gamma": 1.21, "p_amb": 101325.0,
    },
    {
        "name": "14. Vega Zefiro-9 Solid Class",
        "r_t": 0.105, "epsilon": 28.0, "theta_n_deg": 25.0, "theta_e_deg": 12.0,
        "length_frac": 0.80, "Rc_ratio": 1.5, "P0": 7.5e6, "T0": 3400.0, "gamma": 1.18, "p_amb": 10000.0,
    },
    {
        "name": "15. NASA TN D-2553 Back & Cuffel",
        "r_t": 0.0203, "epsilon": 6.25, "theta_n_deg": 20.0, "theta_e_deg": 15.0,
        "length_frac": 0.85, "Rc_ratio": 1.5, "P0": 1.72e6, "T0": 300.0, "gamma": 1.40, "p_amb": 101325.0,
    },
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="artifacts/euler_pinn_v11_11d.pt")
    args = parser.parse_args()

    bench_path = Path(r"C:\Users\Admin\.gemini\antigravity-cli\brain\88be169f-96ee-4778-a546-d74918b752df\scratch\benchmark_results.json")
    with open(bench_path) as f:
        existing = json.load(f)

    all_rows = existing + [{"case": c, "ref": _1d_ref(c)} for c in INDEPENDENT_CASES]
    model = _get_model(args.ckpt)

    f_e, i_e, m_e, p_e = [], [], [], []
    print(f"Benchmarking {args.ckpt} on {len(all_rows)} literature cases (10 existing + 5 independent):")
    print("Case | F_err% | Isp_err% | Me_err% | Pe_err%")
    for row in all_rows:
        c = row["case"]
        r = row["ref"]
        with torch.no_grad():
            perf = evaluate_nozzle_performance(
                model,
                torch.tensor(c["r_t"], dtype=torch.float32),
                torch.tensor(c["epsilon"], dtype=torch.float32),
                torch.tensor(c["theta_n_deg"], dtype=torch.float32),
                torch.tensor(c["theta_e_deg"], dtype=torch.float32),
                length_frac=torch.tensor(c["length_frac"], dtype=torch.float32),
                Rc_ratio=torch.tensor(c["Rc_ratio"], dtype=torch.float32),
                p_amb=c["p_amb"],
                viscous=False,
                P0=c["P0"],
                T0=c["T0"],
                gamma=c["gamma"],
            )
        F = float(perf["thrust"])
        Isp = float(perf["isp"])
        Me = float(perf["mach_exit"])
        Pe = float(perf["p_exit"])
        fe = abs(F - r["F"]) / r["F"] * 100.0
        ie = abs(Isp - r["Isp"]) / r["Isp"] * 100.0
        me = abs(Me - r["Me"]) / r["Me"] * 100.0
        pe = abs(Pe - r["Pe"]) / r["Pe"] * 100.0
        f_e.append(fe)
        i_e.append(ie)
        m_e.append(me)
        p_e.append(pe)
        print(f"{c['name'][:34]:34s} | {fe:5.1f}% | {ie:7.1f}% | {me:6.1f}% | {pe:6.1f}%")

    print("-" * 72)
    print(f"MEAN (15 cases) | F={statistics.mean(f_e):.2f}% | Isp={statistics.mean(i_e):.2f}% | Me={statistics.mean(m_e):.2f}% | Pe={statistics.mean(p_e):.2f}%")


if __name__ == "__main__":
    main()

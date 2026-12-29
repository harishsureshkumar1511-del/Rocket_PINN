"""
CLI Runner for Rao Parabolic Bell Nozzle PINN (Train, Validate & Optimize).

Usage:
  python scripts/run_pipeline.py --mode train --euler --epochs 1000
  python scripts/run_pipeline.py --mode validate --ckpt artifacts/ns_pinn_v2.pt
  python scripts/run_pipeline.py --mode optimize --ckpt artifacts/ns_pinn_v2.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import torch
import yaml

from src.data_generator.sampler import (
    generate_rao_bell_quasi1d_batch,
    load_openfoam_2d_data_batch,
    load_quasi1d_data_batch,
)
from src.evaluation.validate import validate_pinn
from src.models.pinn import NozzlePINN, load_nozzle_pinn_from_state_dict
from src.optimization.shape_optimizer import multi_start_optimize_rao_bell
from src.training.trainer import train_pinn


def main() -> None:
    parser = argparse.ArgumentParser(description="Rao Bell Nozzle PINN Pipeline")
    parser.add_argument("--mode", choices=["train", "optimize", "validate"], required=True)
    parser.add_argument("--config", default=str(ROOT_DIR / "config" / "nozzle_config.yaml"))
    parser.add_argument("--ckpt", default="artifacts/ns_pinn_v2.pt")
    parser.add_argument("--init-ckpt", default=None, help="Optional warm-start checkpoint for transfer learning")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lbfgs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--collocation", type=int, default=None)
    parser.add_argument("--boundary", type=int, default=None)
    parser.add_argument("--euler", action="store_true", help="Use fast inviscid Euler instead of viscous NS")
    parser.add_argument("--universal-euler", action="store_true", help="Use 11D universal Euler (+P0, T0, gamma inputs)")
    parser.add_argument("--residual-1d", action="store_true", help="Use 1D isentropic base state + 2D residual parameterization")
    parser.add_argument("--no-data", action="store_true", help="Disable quasi-1D data anchoring")
    parser.add_argument("--csv-data", action="store_true", help="Anchor on conical CSV instead of matched Rao bell quasi-1D")
    parser.add_argument("--openfoam-csv", default=None, help="Optional 2D OpenFOAM field CSV for viscous loss_data anchoring")
    parser.add_argument("--save-every", type=int, default=250, help="Periodic checkpoint interval in Adam epochs")
    parser.add_argument("--p-amb", type=float, default=0.0, help="Ambient back-pressure [Pa] for shape optimization (0 = vacuum)")
    parser.add_argument("--mass-weight", type=float, default=0.02, help="Surface-area structural mass penalty weight for optimization")
    parser.add_argument("--out", default=None, help="Optional output JSON path for --mode optimize (default: solver/altitude-tagged)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["gas"] = {k: float(v) for k, v in cfg["gas"].items()}
    cfg["training"]["adam_lr"] = float(cfg["training"]["adam_lr"])
    seed = int(cfg["training"].get("seed", 42))

    model = NozzlePINN(
        **cfg["gas"],
        hidden_dim=cfg["model"]["hidden_dim"],
        hidden_layers=cfg["model"]["hidden_layers"],
        activation=cfg["model"].get("activation", "tanh"),
        bounds=cfg["nozzle_design_bounds"],
        in_dim=11 if (args.euler and args.universal_euler) else (8 if args.euler else 9),
        residual_1d=args.residual_1d or ("v16" in str(args.ckpt)),
    )

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT_DIR / ckpt_path

    def _load_ckpt_into_model(path: Path) -> NozzlePINN:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        m = load_nozzle_pinn_from_state_dict(
            sd,
            cfg["gas"],
            activation=cfg["model"].get("activation", "tanh"),
            bounds=cfg["nozzle_design_bounds"],
        )
        if args.residual_1d or ("v16" in str(path)):
            m.residual_1d = True
        return m

    if args.mode == "train":
        if args.init_ckpt:
            init_path = Path(args.init_ckpt)
            if not init_path.is_absolute():
                init_path = ROOT_DIR / init_path
            sd_init = torch.load(init_path, map_location="cpu", weights_only=True)
            h_dim = int(sd_init["net.0.weight"].shape[0])
            h_layers = max(1, (len(sd_init) // 2) - 1)
            target_in = (
                11 if (args.euler and args.universal_euler)
                else (int(sd_init["net.0.weight"].shape[1]) if args.euler else max(9, int(sd_init["net.0.weight"].shape[1])))
            )
            model = NozzlePINN(
                **cfg["gas"],
                hidden_dim=h_dim,
                hidden_layers=h_layers,
                activation=cfg["model"].get("activation", "tanh"),
                bounds=cfg["nozzle_design_bounds"],
                in_dim=target_in,
                residual_1d=args.residual_1d or ("v16" in str(args.ckpt)),
            )
            model.load_warm_start(sd_init)
            print(f"Warm-started model weights from {init_path} ({h_dim}w, in_dim={target_in})")

        adam_epochs = args.epochs if args.epochs is not None else cfg["training"]["adam_epochs"]
        lbfgs_iter = args.lbfgs if args.lbfgs is not None else cfg["training"]["lbfgs_max_iter"]
        adam_lr = args.lr if args.lr is not None else cfg["training"]["adam_lr"]
        n_collocation = args.collocation if args.collocation is not None else cfg["training"]["n_collocation"]
        n_boundary = args.boundary if args.boundary is not None else cfg["training"]["n_boundary"]
        if args.no_data:
            data_batch = None
        elif args.openfoam_csv:
            of_path = Path(args.openfoam_csv)
            if not of_path.is_absolute():
                of_path = ROOT_DIR / of_path
            data_batch = load_openfoam_2d_data_batch(csv_path=str(of_path), n_samples=2048, seed=seed)
            print(f"Loaded 2D OpenFOAM anchoring batch ({len(data_batch['x'])} pts) from {of_path}")
        elif args.csv_data:
            data_batch = load_quasi1d_data_batch(
                csv_path=str(ROOT_DIR / "Rocket" / "synthetic_quasi1d_nozzle_fields.csv"),
                **{k: cfg["gas"][k] for k in ("P0", "T0", "R")},
                gamma_target=cfg["gas"]["gamma"],
                eps_bounds=tuple(cfg["nozzle_design_bounds"]["epsilon"]),
                seed=seed,
            )
        else:
            torch.manual_seed(seed)
            data_batch = generate_rao_bell_quasi1d_batch(
                cfg["nozzle_design_bounds"], n_samples=512, **cfg["gas"],
                universal_gas=(args.euler and args.universal_euler),
            )

        history = train_pinn(
            model,
            cfg["nozzle_design_bounds"],
            cfg["gas"],
            adam_epochs=adam_epochs,
            adam_lr=adam_lr,
            lbfgs_max_iter=lbfgs_iter,
            n_collocation=n_collocation,
            n_boundary=n_boundary,
            viscous=not args.euler,
            data_batch=data_batch,
            seed=seed,
            checkpoint_path=ckpt_path,
            checkpoint_interval=args.save_every,
        )
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint to {ckpt_path} | Final loss: {history[-1]}")

    elif args.mode == "optimize":
        model = _load_ckpt_into_model(ckpt_path)
        res = multi_start_optimize_rao_bell(
            model,
            cfg["nozzle_design_bounds"],
            p_amb=args.p_amb,
            mass_weight=args.mass_weight,
            viscous=not args.euler,
        )
        if args.out:
            out_json = Path(args.out)
            if not out_json.is_absolute():
                out_json = ROOT_DIR / out_json
        else:
            solver_tag = "euler" if args.euler else "ns"
            p_tag = f"{int(round(args.p_amb))}pa"
            out_json = ckpt_path.parent / f"optimized_rao_bell_{solver_tag}_{p_tag}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved optimization to {out_json}")
        print(f"Optimized Rao Bell (multi-start, p_amb={args.p_amb} Pa):", res)

    elif args.mode == "validate":
        model = _load_ckpt_into_model(ckpt_path)
        metrics = validate_pinn(
            model, bounds=cfg["nozzle_design_bounds"],
            out_dir=str(ckpt_path.parent), viscous=not args.euler,
        )
        print("Validation metrics:", metrics)


if __name__ == "__main__":
    main()

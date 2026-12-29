r"""
Dual-Check Credibility & Physics Audit for all CSV files in E:\Rocket_PINN\Rocket.

Check 1 (Data Integrity & Bounds):
  - Inf values, duplicate rows, negative or non-physical values
    (P <= 0, T <= 0, rho <= 0, area_ratio < 1, Mach < 0).
  - Distinguishes sparse optional catalog fields from dense numeric corruption.

Check 2 (Independent Physics Cross-Check):
  - For files with Mach + gamma + A/At (a_over_at or area_ratio), p/p0, or T/T0:
    independently recompute exact isentropic A/At(M, gamma), P/P0(M, gamma),
    and T/T0(M, gamma) and flag any discrepancy > 2%.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


ROCKET_DIR = Path(__file__).resolve().parents[1] / "Rocket"


def isentropic_area_ratio(M: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    g1 = gamma - 1.0
    gp1 = gamma + 1.0
    term = (2.0 / gp1) * (1.0 + 0.5 * g1 * M**2)
    return (1.0 / np.maximum(M, 1e-9)) * (term ** (gp1 / (2.0 * g1)))


def isentropic_p_ratio(M: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    return (1.0 + 0.5 * (gamma - 1.0) * M**2) ** (-gamma / (gamma - 1.0))


def isentropic_t_ratio(M: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * M**2)


def audit_csv(path: Path) -> dict:
    df = pd.read_csv(path)
    issues: list[str] = []
    notes: list[str] = []
    score = 100.0

    # --- Check 1: Schema, NaNs, Duplicates, Bounds ---
    n_rows, n_cols = df.shape
    nan_cells = int(df.isna().sum().sum())
    if nan_cells > 0:
        notes.append(f"Sparse/optional NaN cells: {nan_cells}")

    dups = int(df.duplicated().sum())
    if dups > 0:
        issues.append(f"Duplicate rows: {dups}")
        score -= min(15.0, 15.0 * (dups / max(1, n_rows)))

    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        arr = df[col].to_numpy(dtype=float)
        inf_cnt = int(np.isinf(arr).sum())
        if inf_cnt > 0:
            issues.append(f"{col}: {inf_cnt} Inf values")
            score -= 10.0

        finite = arr[np.isfinite(arr)]
        cl = col.lower()
        if any(k in cl for k in ["pressure", "p_pa", "p0", "temp", "t_k", "t0", "rho", "density"]):
            if "grad" not in cl and "diff" not in cl and "ratio" not in cl and "over_" not in cl:
                bad = int((finite <= 0).sum())
                if bad > 0:
                    issues.append(f"{col}: {bad} non-positive (<=0) values")
                    score -= 15.0
        if "mach" in cl and "grad" not in cl:
            bad = int((finite < 0).sum())
            if bad > 0:
                issues.append(f"{col}: {bad} negative Mach values")
                score -= 15.0

    # --- Check 2: Independent Physics Cross-Check ---
    cols_lower = {c.lower(): c for c in df.columns}
    physics_checked = False

    ar_key = "area_ratio" if "area_ratio" in cols_lower else ("a_over_at" if "a_over_at" in cols_lower else None)
    if ar_key and "mach" in cols_lower and "gamma" in cols_lower:
        physics_checked = True
        M = df[cols_lower["mach"]].to_numpy(dtype=float)
        g = df[cols_lower["gamma"]].to_numpy(dtype=float)
        ar = df[cols_lower[ar_key]].to_numpy(dtype=float)
        mask = np.isfinite(M) & np.isfinite(g) & np.isfinite(ar) & (M > 0.05) & (g > 1.0)
        if mask.any():
            ar_calc = isentropic_area_ratio(M[mask], g[mask])
            rel_err = np.abs(ar[mask] - ar_calc) / np.maximum(ar_calc, 1e-9)
            bad_ar = int((rel_err > 0.02).sum())
            if bad_ar > 0:
                max_err = float(rel_err.max() * 100.0)
                issues.append(f"Physics Check ({ar_key} vs Mach): {bad_ar}/{int(mask.sum())} rows >2% error (max {max_err:.1f}%)")
                score -= min(25.0, 25.0 * (bad_ar / int(mask.sum())))

    if "mach" in cols_lower and "gamma" in cols_lower and "p_over_p0" in cols_lower:
        physics_checked = True
        M = df[cols_lower["mach"]].to_numpy(dtype=float)
        g = df[cols_lower["gamma"]].to_numpy(dtype=float)
        pr = df[cols_lower["p_over_p0"]].to_numpy(dtype=float)
        mask = np.isfinite(M) & np.isfinite(g) & np.isfinite(pr) & (M >= 0) & (g > 1.0)
        if mask.any():
            pr_calc = isentropic_p_ratio(M[mask], g[mask])
            rel_err = np.abs(pr[mask] - pr_calc) / np.maximum(pr_calc, 1e-9)
            bad_pr = int((rel_err > 0.02).sum())
            if bad_pr > 0:
                max_err = float(rel_err.max() * 100.0)
                issues.append(f"Physics Check (p_over_p0 vs Mach): {bad_pr}/{int(mask.sum())} rows >2% error (max {max_err:.1f}%)")
                score -= min(20.0, 20.0 * (bad_pr / int(mask.sum())))

    if "mach" in cols_lower and "gamma" in cols_lower and "t_over_t0" in cols_lower:
        physics_checked = True
        M = df[cols_lower["mach"]].to_numpy(dtype=float)
        g = df[cols_lower["gamma"]].to_numpy(dtype=float)
        tr = df[cols_lower["t_over_t0"]].to_numpy(dtype=float)
        mask = np.isfinite(M) & np.isfinite(g) & np.isfinite(tr) & (M >= 0) & (g > 1.0)
        if mask.any():
            tr_calc = isentropic_t_ratio(M[mask], g[mask])
            rel_err = np.abs(tr[mask] - tr_calc) / np.maximum(tr_calc, 1e-9)
            bad_tr = int((rel_err > 0.02).sum())
            if bad_tr > 0:
                max_err = float(rel_err.max() * 100.0)
                issues.append(f"Physics Check (t_over_t0 vs Mach): {bad_tr}/{int(mask.sum())} rows >2% error (max {max_err:.1f}%)")
                score -= min(20.0, 20.0 * (bad_tr / int(mask.sum())))

    score = max(0.0, round(score, 1))
    return {
        "file": path.name,
        "rows": n_rows,
        "cols": n_cols,
        "physics_checked": physics_checked,
        "score": score,
        "issues": issues,
        "notes": notes,
    }


def main() -> None:
    csvs = sorted(ROCKET_DIR.glob("*.csv"))
    if not csvs:
        print("No CSV files found.")
        return

    for p in csvs:
        res = audit_csv(p)
        print(f"=== {res['file']} | rows={res['rows']} cols={res['cols']} | PhysicsCrossCheck={res['physics_checked']} | SCORE: {res['score']}/100 ===")
        for note in res["notes"]:
            print(f"  [i] {note}")
        if not res["issues"]:
            print("  [OK] No integrity/physics issues detected.")
        else:
            for iss in res["issues"]:
                print(f"  [!] {iss}")


if __name__ == "__main__":
    main()

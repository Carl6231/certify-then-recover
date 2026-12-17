"""M3. patient-level split-conformal certification and paired draws.

Evaluates strictly oracle-free spatial cell-mixing certification across:
  1. Real virtual staining models (`vm_CD3`, `projected_T`) + matched shift-dispersion L1 ablation (`vm_CD3_shift`).
  2. Real high-accuracy measured protein positive control (`actual_T`, log1p-transformed).
  3. Calibrated synthetic accuracy tiers (85%, 90%, 95%, 98%) comparing i.i.d. vs spatially correlated
     (Gaussian-random-field homophilic) errors on the exact 686 real tumor tissue graphs.

Strictly patient-isolated 3-way splits (Train / Cal / Test) ensure zero leakage across patients:
  - Train patients fit non-oracle thresholds, empirical FP/FN rates, cell error-probability calibrators
    (LogisticRegression on strictly label-free features), and score standardization parameters.
  - Cal patients compute exact finite-sample conformal order statistics at level 1 - alpha (alpha = 0.10).
  - Test patients are evaluated out-of-sample using identification.solve_bounds(...) with certified
    primal/dual bounds and escalation of undecided patients. L2_joint is a window-only sensitivity
    tier. Six fine statuses retain the original four-way classification for existing readers.
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable

# Prevent BLAS/HiGHS OpenMP thread oversubscription across worker processes
if __name__ in ("__main__", "__mp_main__"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix
from scipy.stats import norm

from certify_then_recover.identification import (
    FieldGraph,
    STATUS_MIXED,
    STATUS_NON_ID,
    STATUS_SEGREGATED,
    STATUS_UNDECIDED,
    dyadic_error_corr,
    load_fields,
    mixing_stats,
    solve_bounds,
)
from certify_then_recover.stats_utils import R38_RESULTS, RESULTS, STUDIES, ci, flip, patient_weights, seed, sign_test

EPS_TOL = 1e-9
ALPHA_DEFAULT = 0.10
P_CLIP_LO = 0.02
P_CLIP_HI = 0.98
WINDOW_MODES = ("worst_window", "size_aware", "total_error_window")
POOLED_MODES = ("patient_pooled", "total_error_pooled")
BUDGET_MODES = WINDOW_MODES + POOLED_MODES
BASE_TIERS = ("L0_solo", "L0_joint", "L1_joint")
BOUND_KEYS = ("L_dual", "L_primal", "U_primal", "U_dual")
STATUS_PINNED_ZERO = "pinned_zero"
STATUS_STRICT_OPPOSITE_NI = "strict_opposite_ni"
STATUS_ZERO_TOUCH_ONE_SIDED = "zero_touch_one_sided"
NON_ID_FINE = (STATUS_PINNED_ZERO, STATUS_STRICT_OPPOSITE_NI, STATUS_ZERO_TOUCH_ONE_SIDED)
SPATIAL_LAM = 0.65

# Global worker cache (read-only after ProcessPoolExecutor init)
_G_FIELDS: dict[tuple[str, str], FieldGraph] = {}


def _init_worker(fields_list: list[FieldGraph]) -> None:
    global _G_FIELDS
    _G_FIELDS = {(g.study, g.field): g for g in fields_list}


def lp_knapsack_dual_bounds(
    pt_fields: list[FieldGraph],
    a_norm: np.ndarray,
    z_list: list[np.ndarray],
    w_list: list[np.ndarray] | None,
    B_FP_p: int,
    B_FN_p: int,
    B_s_p: float | None = None,
    B_tot_p: int | None = None,
) -> tuple[float, float]:
    """Ultra-fast sound 0-edge-variable LP dual bound (min & max) respecting FP/FN/total/L1/hmix."""
    x_off, b_off, k_ranges = [], [], []
    cur = 0
    for g in pt_fields:
        x_off.append(cur); cur += g.n
    for g, z in zip(pt_fields, z_list):
        kh = int(z.sum())
        bh = g.n - kh
        cap = g.n if B_tot_p is None else int(B_tot_p)
        k_lo = kh - min(kh, int(B_FP_p), cap)
        k_hi = kh + min(bh, int(B_FN_p), cap)
        b_off.append(cur)
        k_ranges.append((k_lo, k_hi))
        if k_lo < k_hi:
            cur += (k_hi - k_lo + 1)
    nvars = cur

    ub_r: list[np.ndarray] = []
    ub_c: list[np.ndarray] = []
    ub_v: list[np.ndarray] = []
    b_ub: list[float] = []
    eq_r: list[np.ndarray] = []
    eq_c: list[np.ndarray] = []
    eq_v: list[np.ndarray] = []
    b_eq: list[float] = []
    ru = re = 0
    fp_cols, fn_cols, all_x, l1_vals = [], [], [], []
    c_min = np.zeros(nvars, dtype=float)
    c_max = np.zeros(nvars, dtype=float)
    const_h0 = 0.0
    const_hm_fixed = 0.0

    for wi, (g, aw, z) in enumerate(zip(pt_fields, a_norm, z_list)):
        xo, bo = x_off[wi], b_off[wi]
        k_lo, k_hi = k_ranges[wi]
        aw_f = float(aw)
        idx_x = xo + np.arange(g.n, dtype=np.int32)
        all_x.append(idx_x)
        fp_cols.append(idx_x[z == 1])
        fn_cols.append(idx_x[z == 0])
        if B_s_p is not None and w_list is not None:
            l1_vals.append(np.asarray(w_list[wi], dtype=float))

        eu, ev = g.edges_u, g.edges_v
        het = (z[eu] != z[ev])
        const_h0 += aw_f * float(het.sum()) / float(g.m)
        d_neg = np.zeros(g.n, dtype=float)
        d_pos = np.zeros(g.n, dtype=float)
        if het.any():
            np.add.at(d_neg, eu[het], 1.0)
            np.add.at(d_neg, ev[het], 1.0)
        hom = ~het
        if hom.any():
            np.add.at(d_pos, eu[hom], 1.0)
            np.add.at(d_pos, ev[hom], 1.0)
        c_min[xo : xo + g.n] = -aw_f * d_neg / float(g.m)
        c_max[xo : xo + g.n] = -aw_f * d_pos / float(g.m)

        if k_lo == k_hi:
            const_hm_fixed += -aw_f * float(g.hmix_table[k_lo])
        else:
            nb = k_hi - k_lo + 1
            b_idx = bo + np.arange(nb, dtype=np.int32)
            c_min[bo : bo + nb] = -aw_f * g.hmix_table[k_lo : k_hi + 1]
            c_max[bo : bo + nb] = aw_f * g.hmix_table[k_lo : k_hi + 1]
            eq_r.append(np.full(nb, re, dtype=np.int32)); eq_c.append(b_idx); eq_v.append(np.ones(nb)); b_eq.append(1.0); re += 1
            ci = 1.0 - 2.0 * z.astype(float)
            eq_r.append(np.full(g.n + nb, re, dtype=np.int32))
            eq_c.append(np.concatenate([idx_x, b_idx]))
            eq_v.append(np.concatenate([ci, -np.arange(k_lo, k_hi + 1, dtype=float)]))
            b_eq.append(float(-int(z.sum()))); re += 1

    fp_arr = np.concatenate(fp_cols) if fp_cols else np.empty(0, dtype=np.int32)
    fn_arr = np.concatenate(fn_cols) if fn_cols else np.empty(0, dtype=np.int32)
    all_x_arr = np.concatenate(all_x) if all_x else np.empty(0, dtype=np.int32)
    if len(fp_arr):
        ub_r.append(np.full(len(fp_arr), ru, dtype=np.int32)); ub_c.append(fp_arr); ub_v.append(np.ones(len(fp_arr))); b_ub.append(float(B_FP_p)); ru += 1
    if len(fn_arr):
        ub_r.append(np.full(len(fn_arr), ru, dtype=np.int32)); ub_c.append(fn_arr); ub_v.append(np.ones(len(fn_arr))); b_ub.append(float(B_FN_p)); ru += 1
    if B_tot_p is not None and len(all_x_arr):
        ub_r.append(np.full(len(all_x_arr), ru, dtype=np.int32)); ub_c.append(all_x_arr); ub_v.append(np.ones(len(all_x_arr))); b_ub.append(float(B_tot_p)); ru += 1
    if B_s_p is not None and l1_vals:
        wv = np.concatenate(l1_vals)
        ub_r.append(np.full(len(all_x_arr), ru, dtype=np.int32)); ub_c.append(all_x_arr); ub_v.append(wv); b_ub.append(float(B_s_p)); ru += 1

    A_ub = csc_matrix((np.concatenate(ub_v), (np.concatenate(ub_r), np.concatenate(ub_c))), shape=(ru, nvars)) if ru else None
    b_ub_arr = np.asarray(b_ub, dtype=float) if ru else None
    A_eq = csc_matrix((np.concatenate(eq_v), (np.concatenate(eq_r), np.concatenate(eq_c))), shape=(re, nvars)) if re else None
    b_eq_arr = np.asarray(b_eq, dtype=float) if re else None

    r_lo = linprog(c_min, A_ub=A_ub, b_ub=b_ub_arr, A_eq=A_eq, b_eq=b_eq_arr, bounds=(0.0, 1.0), method="highs")
    r_hi = linprog(c_max, A_ub=A_ub, b_ub=b_ub_arr, A_eq=A_eq, b_eq=b_eq_arr, bounds=(0.0, 1.0), method="highs")
    L_b = (const_h0 + const_hm_fixed + float(r_lo.fun)) if (r_lo.success and r_lo.fun is not None) else -np.inf
    U_b = (const_h0 + const_hm_fixed - float(r_hi.fun)) if (r_hi.success and r_hi.fun is not None) else np.inf
    return L_b, U_b


def lp_pooled_edge_cut_bounds(
    pt_fields: list[FieldGraph],
    a_norm: np.ndarray,
    z_list: list[np.ndarray],
    w_list: list[np.ndarray] | None,
    B_FP_p: int,
    B_FN_p: int,
    B_s_p: float | None = None,
    B_tot_p: int | None = None,
) -> tuple[float, float]:
    """Sound vectorized LP relaxation of the exact edge-cut + one-hot b_t MILP (1 or many windows)."""
    x_off, e_off, b_off, k_ranges = [], [], [], []
    cur = 0
    for g in pt_fields:
        x_off.append(cur); cur += g.n
    for g in pt_fields:
        e_off.append(cur); cur += g.m
    for g, z in zip(pt_fields, z_list):
        kh = int(z.sum())
        bh = g.n - kh
        cap = g.n if B_tot_p is None else int(B_tot_p)
        k_lo = kh - min(kh, int(B_FP_p), cap)
        k_hi = kh + min(bh, int(B_FN_p), cap)
        b_off.append(cur)
        k_ranges.append((k_lo, k_hi))
        if k_lo < k_hi:
            cur += (k_hi - k_lo + 1)
    nvars = cur

    ub_r: list[np.ndarray] = []
    ub_c: list[np.ndarray] = []
    ub_v: list[np.ndarray] = []
    b_ub: list[float] = []
    eq_r: list[np.ndarray] = []
    eq_c: list[np.ndarray] = []
    eq_v: list[np.ndarray] = []
    b_eq: list[float] = []
    ru = re = 0

    fp_cols, fn_cols, all_x, l1_vals = [], [], [], []
    for wi, (g, z) in enumerate(zip(pt_fields, z_list)):
        xo, bo = x_off[wi], b_off[wi]
        k_lo, k_hi = k_ranges[wi]
        idx_x = xo + np.arange(g.n, dtype=np.int32)
        all_x.append(idx_x)
        fp_cols.append(idx_x[z == 1])
        fn_cols.append(idx_x[z == 0])
        if B_s_p is not None and w_list is not None:
            l1_vals.append(np.asarray(w_list[wi], dtype=float))
        if k_lo < k_hi:
            nb = k_hi - k_lo + 1
            b_idx = bo + np.arange(nb, dtype=np.int32)
            eq_r.append(np.full(nb, re, dtype=np.int32)); eq_c.append(b_idx); eq_v.append(np.ones(nb)); b_eq.append(1.0); re += 1
            ci = 1.0 - 2.0 * z.astype(float)
            eq_r.append(np.full(g.n + nb, re, dtype=np.int32))
            eq_c.append(np.concatenate([idx_x, b_idx]))
            eq_v.append(np.concatenate([ci, -np.arange(k_lo, k_hi + 1, dtype=float)]))
            b_eq.append(float(-int(z.sum()))); re += 1

    fp_arr = np.concatenate(fp_cols) if fp_cols else np.empty(0, dtype=np.int32)
    fn_arr = np.concatenate(fn_cols) if fn_cols else np.empty(0, dtype=np.int32)
    all_x_arr = np.concatenate(all_x) if all_x else np.empty(0, dtype=np.int32)
    if len(fp_arr):
        ub_r.append(np.full(len(fp_arr), ru, dtype=np.int32)); ub_c.append(fp_arr); ub_v.append(np.ones(len(fp_arr))); b_ub.append(float(B_FP_p)); ru += 1
    if len(fn_arr):
        ub_r.append(np.full(len(fn_arr), ru, dtype=np.int32)); ub_c.append(fn_arr); ub_v.append(np.ones(len(fn_arr))); b_ub.append(float(B_FN_p)); ru += 1
    if B_tot_p is not None and len(all_x_arr):
        ub_r.append(np.full(len(all_x_arr), ru, dtype=np.int32)); ub_c.append(all_x_arr); ub_v.append(np.ones(len(all_x_arr))); b_ub.append(float(B_tot_p)); ru += 1
    if B_s_p is not None and l1_vals:
        wv = np.concatenate(l1_vals)
        ub_r.append(np.full(len(all_x_arr), ru, dtype=np.int32)); ub_c.append(all_x_arr); ub_v.append(wv); b_ub.append(float(B_s_p)); ru += 1

    A_eq = csc_matrix((np.concatenate(eq_v), (np.concatenate(eq_r), np.concatenate(eq_c))), shape=(re, nvars)) if re else None
    b_eq_arr = np.asarray(b_eq, dtype=float) if re else None

    out: list[float] = []
    for sense in ("min", "max"):
        sign = 1.0 if sense == "min" else -1.0
        c_obj = np.zeros(nvars, dtype=float)
        const = 0.0
        er_list = list(ub_r); ec_list = list(ub_c); ev_list = list(ub_v); eb_list = [np.asarray(b_ub, dtype=float)]
        r_cur = ru
        for wi, (g, aw, z) in enumerate(zip(pt_fields, a_norm, z_list)):
            xo, eo, bo = x_off[wi], e_off[wi], b_off[wi]
            k_lo, k_hi = k_ranges[wi]
            aw_f = float(aw)
            c_obj[eo : eo + g.m] = sign * aw_f / float(g.m)
            if k_lo == k_hi:
                const += -aw_f * float(g.hmix_table[k_lo])
            else:
                c_obj[bo : bo + (k_hi - k_lo + 1)] = -sign * aw_f * g.hmix_table[k_lo : k_hi + 1]
            m = g.m
            eu, ev = g.edges_u, g.edges_v
            ci = 1.0 - 2.0 * z.astype(float)
            r1 = r_cur + np.arange(m, dtype=np.int32)
            r2 = r_cur + m + np.arange(m, dtype=np.int32)
            r_cur += 2 * m
            ie = eo + np.arange(m, dtype=np.int32)
            er_list.append(np.concatenate([r1, r1, r1, r2, r2, r2]))
            ec_list.append(np.concatenate([xo + eu, xo + ev, ie, xo + eu, xo + ev, ie]))
            if sense == "min":
                ev_list.append(np.concatenate([ci[eu], -ci[ev], -np.ones(m), -ci[eu], ci[ev], -np.ones(m)]))
                eb_list.append(np.concatenate([(z[ev] - z[eu]).astype(float), (z[eu] - z[ev]).astype(float)]))
            else:
                ev_list.append(np.concatenate([-ci[eu], -ci[ev], np.ones(m), ci[eu], ci[ev], np.ones(m)]))
                eb_list.append(np.concatenate([(z[eu] + z[ev]).astype(float), (2.0 - z[eu] - z[ev]).astype(float)]))
        A_ub = csc_matrix((np.concatenate(ev_list), (np.concatenate(er_list), np.concatenate(ec_list))), shape=(r_cur, nvars))
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate(eb_list), A_eq=A_eq, b_eq=b_eq_arr, bounds=(0.0, 1.0), method="highs")
        if res.success and res.fun is not None and np.isfinite(res.fun):
            out.append((float(res.fun) + const) if sense == "min" else (-float(res.fun) + const))
        else:
            out.append(-np.inf if sense == "min" else np.inf)
    return out[0], out[1]


def _worker_solve_window(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint for parallel window-level exact solve_bounds (with optional sound LP-NI mode)."""
    t0 = time.perf_counter()
    g = _G_FIELDS[(task["study"], task["field"])]
    z = task["z"]
    lp_ni = bool(task.get("lp_only_if_ni", False))
    b_fp, b_fn, b_total = task["b_fp"], task["b_fn"], task["b_total"]
    w, b_s = task["w"], task["b_s"]
    rho_bounds = task["rho_bounds"]

    # Sound fast path on large already-NI windows (uniformly enabled by caller): greedy primal -> exact LP dual.
    lp_mode = str(task.get("lp_ni_mode", "edge" if lp_ni else "none"))
    if lp_ni and task["need_tight"] and (b_fp + b_fn > 0) and (b_total is None or b_total > 0):
        w_safe = w if w is not None else np.zeros(g.n, dtype=float)
        if rho_bounds is None:
            lp, up = _greedy_patient_pooled_primal([g], np.ones(1), [z], [w_safe], b_fp, b_fn, b_s, b_total)
        else:
            from certify_then_recover.identification import _primal_local_search
            lp, up, _, _ = _primal_local_search(
                g, z, b_fp, b_fn, False, b_total, w, b_s, task["p"], rho_bounds,
                n_restarts=2, seed_offset=task["seed_offset"],
            )
        if np.isfinite(lp) and np.isfinite(up) and lp <= 1e-8 and up >= -1e-8:
            from certify_then_recover.identification import _analytic_outer_bounds
            ld_a, ud_a, _, _ = _analytic_outer_bounds(g, z, b_fp, b_fn, False, b_total)
            if lp_mode == "knapsack":
                ld_lp, ud_lp = lp_knapsack_dual_bounds([g], np.ones(1), [z], [w_safe], b_fp, b_fn, b_s, b_total)
            else:
                ld_lp, ud_lp = lp_pooled_edge_cut_bounds([g], np.ones(1), [z], [w_safe], b_fp, b_fn, b_s, b_total)
            L_d = min(lp, max(ld_a, ld_lp))
            U_d = max(up, min(ud_a, ud_lp))
            return {
                "key": task["key"],
                "L_dual": float(L_d),
                "L_primal": float(lp),
                "U_primal": float(up),
                "U_dual": float(U_d),
                "status": classify_status(L_d, lp, up, U_d),
                "stage": 3,
                "runtime": float(time.perf_counter() - t0),
                "infeasible": False,
            }

    res = solve_bounds(
        g,
        z,
        mode="inverse",
        b_fp=b_fp,
        b_fn=b_fn,
        b_total=b_total,
        exact_counts=False,
        cell_weights=w,
        weight_budget=b_s,
        p_err=task["p"],
        rho_bounds=rho_bounds,
        need_tight_bounds=task["need_tight"],
        time_limit=task["time_limit"],
        mip_rel_gap=task["mip_rel_gap"],
        seed_offset=task["seed_offset"],
    )
    L_d, L_p, U_p, U_d = float(res.L_dual), float(res.L_primal), float(res.U_primal), float(res.U_dual)
    # Tighten timed-out MILP dual bounds with the exact edge-cut LP relaxation (always sound even with rho_bounds).
    if (not res.infeasible) and task["need_tight"] and ((U_d - U_p) + (L_p - L_d) > 1e-3):
        w_safe = w if w is not None else np.zeros(g.n, dtype=float)
        ld_lp, ud_lp = lp_pooled_edge_cut_bounds([g], np.ones(1), [z], [w_safe], b_fp, b_fn, b_s, b_total)
        if np.isfinite(ld_lp):
            L_d = min(L_p, max(L_d, ld_lp))
        if np.isfinite(ud_lp):
            U_d = max(U_p, min(U_d, ud_lp))
    return {
        "key": task["key"],
        "L_dual": L_d,
        "L_primal": L_p,
        "U_primal": U_p,
        "U_dual": U_d,
        "status": classify_status(L_d, L_p, U_p, U_d) if not res.infeasible else str(res.status),
        "stage": int(res.stage_decided),
        "runtime": float(time.perf_counter() - t0),
        "infeasible": bool(res.infeasible),
    }


def _worker_solve_pooled(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint for parallel patient-pooled bounds calls."""
    pt_fields = [_G_FIELDS[(st, fid)] for st, fid in task["field_keys"]]
    res = solve_patient_pooled_bounds(
        pt_fields=pt_fields,
        a_norm=task["a_norm"],
        z_list=task["z_list"],
        w_list=task["w_list"],
        B_FP_p=task["B_FP_p"],
        B_FN_p=task["B_FN_p"],
        B_tot_p=task["B_tot_p"],
        B_s_p=task["B_s_p"],
        need_tight=task["need_tight"],
        time_limit=task["time_limit"],
        mip_rel_gap=task["mip_rel_gap"],
        lp_only_if_ni=bool(task.get("lp_only_if_ni", False)),
        lp_ni_mode=str(task.get("lp_ni_mode", "edge")),
    )
    res["key"] = task["key"]
    return res


def classify_status_fine(L_dual: float, L_primal: float, U_primal: float, U_dual: float, tol: float = 1e-8) -> str:
    """Distinguish opposite-sign witnesses from contact with zero."""
    if L_dual > tol:
        return STATUS_MIXED
    if U_dual < -tol:
        return STATUS_SEGREGATED
    if abs(L_dual) <= tol and abs(U_dual) <= tol:
        return STATUS_PINNED_ZERO
    if L_primal < -tol and U_primal > tol:
        return STATUS_STRICT_OPPOSITE_NI
    if L_primal <= tol and U_primal >= -tol:
        return STATUS_ZERO_TOUCH_ONE_SIDED
    return STATUS_UNDECIDED


def classify_status(L_dual: float, L_primal: float, U_primal: float, U_dual: float, tol: float = 1e-8) -> str:
    fine = classify_status_fine(L_dual, L_primal, U_primal, U_dual, tol)
    return STATUS_NON_ID if fine in NON_ID_FINE else fine


def load_shift_dispersion() -> dict[tuple[str, str, int], float]:
    """Load strictly label-free per-cell vm_CD3 shift SD from R38 phase & cycle readings."""
    disp: dict[tuple[str, str, int], float] = {}
    for fname in ("phase_readings.csv.gz", "cycle_readings.csv.gz"):
        p = R38_RESULTS / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, usecols=["study", "field", "cid", "vm_CD3"])
        grp = df.groupby(["study", "field", "cid"], sort=False)["vm_CD3"].std(ddof=0)
        for (st, fld, cid), val in grp.items():
            disp[(str(st), str(fld), int(cid))] = float(val) if np.isfinite(val) else 0.0
    return disp


def prepare_fields(verify_against_r38: bool = True, *, load_shift: bool = True) -> tuple[list[FieldGraph], dict[tuple[str, str], dict[str, Any]]]:
    """Load verified 686 FieldGraphs from M1 and attach patient weights + label-free shift dispersion."""
    graphs = load_fields(studies=STUDIES, verify_against_r38=verify_against_r38)
    shift_map = load_shift_dispersion() if load_shift else {}
    meta_df = pd.DataFrame(
        [{"study": g.study, "patient": g.patient, "core": g.core, "field": g.field} for g in graphs]
    )
    w_all = patient_weights(meta_df, patient_col="patient", core_col="core")
    assert meta_df["patient"].nunique() == 112 == len(meta_df[["study", "patient"]].drop_duplicates())
    extras: dict[tuple[str, str], dict[str, Any]] = {}
    for g, w in zip(graphs, w_all):
        s_vals = np.array([shift_map.get((g.study, g.field, int(c)), np.nan) for c in g.cid], dtype=float)
        has_shift = bool(np.isfinite(s_vals).all())
        if not has_shift:
            s_vals = np.zeros(g.n, dtype=float)
        extras[(g.study, g.field)] = {
            "a_pw": float(w),
            "shift_std": s_vals,
            "has_shift": has_shift,
            "actual_T_log": np.log1p(np.maximum(g.scores["actual_T"], 0.0)),
            "D_true": float(mixing_stats(g, g.y_true)["D"]),
        }
    assert len(graphs) == 686
    assert sum(g.n for g in graphs) == 43860
    assert sum(g.m for g in graphs) == 243998
    return graphs, extras


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA_DEFAULT) -> float:
    """Exact finite-sample split-conformal quantile: order stat ceil((n+1)*(1-alpha))."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[max(0, k - 1)])


def make_5fold_patient_splits(patients: list[str], tag: str, min_cal: int = 10) -> list[tuple[set[str], set[str], set[str]]]:
    """Deterministic 5-fold patient-isolated (Train, Cal, Test) splits with guaranteed N_cal >= min_cal."""
    pts = np.array(sorted(set(patients)))
    n_pts = len(pts)
    rng = np.random.default_rng(seed(tag))
    pts = pts[rng.permutation(n_pts)]
    folds = np.array_split(pts, 5)
    splits: list[tuple[set[str], set[str], set[str]]] = []
    seen_test: set[str] = set()
    for fi in range(5):
        te = set(folds[fi].tolist())
        rem = np.concatenate([folds[j] for j in range(5) if j != fi])
        n_cal = max(min_cal, int(math.ceil(0.52 * len(rem))))
        n_cal = min(n_cal, len(rem) - 4)
        rem_rot = np.roll(rem, fi * 3)
        cal = set(rem_rot[:n_cal].tolist())
        tr = set(rem_rot[n_cal:].tolist())
        assert len(tr & cal) == 0 and len(tr & te) == 0 and len(cal & te) == 0
        assert (tr | cal | te) == set(pts.tolist())
        seen_test |= te
        splits.append((tr, cal, te))
    assert seen_test == set(pts.tolist())
    return splits


def make_random_3way_split(patients: list[str], rng: np.random.Generator, min_cal: int = 10) -> tuple[set[str], set[str], set[str]]:
    """Single random patient-isolated (Train, Cal, Test) split for Monte Carlo coverage verification."""
    pts = np.array(sorted(set(patients)))
    pts = pts[rng.permutation(len(pts))]
    n_pts = len(pts)
    n_te = max(4, int(round(0.20 * n_pts)))
    rem = pts[n_te:]
    n_cal = max(min_cal, int(math.ceil(0.52 * len(rem))))
    n_cal = min(n_cal, len(rem) - 4)
    return set(rem[n_cal:].tolist()), set(rem[:n_cal].tolist()), set(pts[:n_te].tolist())


def _locked_splits(fields: list[FieldGraph], study_label: str, use_shift: bool, repeat_id: int = 0):
    scope = "shift" if use_shift else "all"
    split_tag = f"m3_split:{study_label}:{scope}:rep{repeat_id}"
    return make_5fold_patient_splits([g.patient for g in fields], tag=split_tag, min_cal=10)


def verify_split_invariance(patient_rows: list[dict[str, Any]]) -> None:
    """Check complete patient sets and exact held-out predictions across budgets and tiers."""
    by_config = {}
    paired = {}
    folds = {}
    for row in patient_rows:
        model, pid = row["model"], row["patient"]
        arm = row.get("error_structure", row.get("err_type"))
        if not arm:
            arm = next((s for s in ("iid", "spatial_corr") if model == s or model.endswith("_" + s)), None)
        scope = row.get("scope", "shift" if model == "vm_CD3_shift" else "all")
        split_key = (row["study"], scope, row.get("repeat_id", 0))
        config = (*split_key, model, row["rule"], row.get("draw_id"), arm, row.get("target_acc"))
        mode = row["budget_mode"]
        modes = by_config.setdefault(config, {})
        modes.setdefault(mode, set()).add(pid)
        observed = (row["fold"], row["D_obs"], row["D_true"])
        ref = folds.setdefault((config, pid), observed)
        assert (ref[0] == observed[0] and abs(ref[1] - observed[1]) == 0.0
                and abs(ref[2] - observed[2]) == 0.0), (config, mode, pid, ref, observed)
        if arm in ("iid", "spatial_corr"):
            base = "" if model == arm else model.removesuffix("_" + arm)
            key = (*split_key, base, row["rule"], row.get("target_acc"), row.get("draw_id"))
            arms = paired.setdefault(key, {})
            arms.setdefault(arm, {})[(mode, pid)] = (row["fold"], row["D_true"])

    for config, modes in by_config.items():
        expected = next(iter(modes.values()))
        assert all(patients == expected for patients in modes.values()), f"Patient mismatch: {config}"
    for key, arms in paired.items():
        assert set(arms) == {"iid", "spatial_corr"}, f"Missing paired arm: {key}"
        assert arms["iid"] == arms["spatial_corr"], f"Paired fold or truth mismatch: {key}"


def fit_nonoracle_predictor(
    tr_fields: list[FieldGraph],
    score_fn: Callable[[FieldGraph], np.ndarray],
    rule: str,
) -> Callable[[FieldGraph], tuple[np.ndarray, np.ndarray, float]]:
    """Fit strictly oracle-free prediction rule on training patients ONLY."""
    if rule == "half_count":
        def pred_half(g: FieldGraph) -> tuple[np.ndarray, np.ndarray, float]:
            s = np.asarray(score_fn(g), dtype=float)
            k = g.n // 2
            order = np.lexsort((g.ties, -s))
            yh = np.zeros(g.n, dtype=np.int8)
            yh[order[:k]] = 1
            cut = 0.5 * (float(s[order[k - 1]]) + float(s[order[k]])) if 0 < k < g.n else float(np.median(s))
            return s, yh, cut
        return pred_half

    if rule == "youden_z":
        def zscore(g: FieldGraph) -> np.ndarray:
            s = np.asarray(score_fn(g), dtype=float)
            sd = float(np.std(s))
            return (s - float(np.mean(s))) / sd if sd > 1e-12 else np.zeros_like(s)

        xtr = np.concatenate([zscore(g) for g in tr_fields])
        ytr = np.concatenate([g.y_true for g in tr_fields])
        qs = np.unique(np.quantile(xtr, np.linspace(0.02, 0.98, 97)))
        t_star = float(qs[int(np.argmax([(xtr > t)[ytr == 1].mean() + (~(xtr > t))[ytr == 0].mean() - 1.0 for t in qs]))])

        def pred_z(g: FieldGraph) -> tuple[np.ndarray, np.ndarray, float]:
            s = zscore(g)
            return s, (s > t_star).astype(np.int8), t_star
        return pred_z

    if rule == "youden_raw":
        xtr = np.concatenate([np.asarray(score_fn(g), dtype=float) for g in tr_fields])
        ytr = np.concatenate([g.y_true for g in tr_fields])
        qs = np.unique(np.quantile(xtr, np.linspace(0.02, 0.98, 97)))
        t_star = (
            float(qs[int(np.argmax([(xtr > t)[ytr == 1].mean() + (~(xtr > t))[ytr == 0].mean() - 1.0 for t in qs]))])
            if len(qs) > 0
            else 0.0
        )

        def pred_raw(g: FieldGraph) -> tuple[np.ndarray, np.ndarray, float]:
            s = np.asarray(score_fn(g), dtype=float)
            return s, (s > t_star).astype(np.int8), t_star
        return pred_raw

    raise ValueError(f"Unknown non-oracle rule: {rule}")


def cell_risk_features(
    g: FieldGraph,
    sc: np.ndarray,
    yh: np.ndarray,
    cutoff: float,
    shift_std: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly label-free per-cell features for L1 error-probability calibration."""
    n = g.n
    nb_sum = np.zeros(n, dtype=float)
    np.add.at(nb_sum, g.edges_u, sc[g.edges_v])
    np.add.at(nb_sum, g.edges_v, sc[g.edges_u])
    nb_mean = np.where(g.degree > 0, nb_sum / np.maximum(g.degree, 1), sc)
    sc_sd = max(float(np.std(sc)), 1e-6)
    margin = np.abs(sc - cutoff) / sc_sd
    nb_diff = np.abs(sc - nb_mean) / sc_sd
    deg_norm = g.degree.astype(float) / max(1, n - 1)
    cols = [margin, np.log1p(margin), yh.astype(float), deg_norm, np.full(n, math.log(n)), nb_diff]
    if shift_std is not None:
        cols.append(shift_std / sc_sd)
    return np.column_stack(cols)


def _pooled_scores(items: list[dict[str, Any]], mode: str) -> tuple[float, float, float, float]:
    fp, fn, k, b = (sum(it[name] for it in items) for name in ("fp", "fn", "khat", "bhat"))
    if mode == "total_error_pooled":
        s0 = (fp + fn) / (k + b)
    else:
        s0 = max(fp / max(1, k), fn / max(1, b))
    risk = sum(it["risk_true"] for it in items)
    mu = sum(it["mu_w"] for it in items)
    sigma = math.sqrt(sum(it["sig_w"] ** 2 - 1.0 for it in items) + 1.0)
    return s0, (risk - mu) / sigma, mu, sigma


def fit_split_conformal(
    tr_fields: list[FieldGraph],
    cal_fields: list[FieldGraph],
    extras: dict[tuple[str, str], dict[str, Any]],
    score_fn: Callable[[FieldGraph], np.ndarray],
    rule: str,
    l0_mode: str,
    alpha: float = ALPHA_DEFAULT,
    use_shift: bool = False,
) -> dict[str, Any]:
    """Fit predictor + L1 calibrator on Train, then calibrate L0/L1/L2 quantiles on Cal ONLY."""
    pred_fn = fit_nonoracle_predictor(tr_fields, score_fn, rule)

    X_list, E_list = [], []
    tot_fp = tot_k = tot_fn = tot_b = 0
    for g in tr_fields:
        sc, yh, cut = pred_fn(g)
        err = (yh != g.y_true).astype(int)
        sh = extras[(g.study, g.field)]["shift_std"] if use_shift else None
        X_list.append(cell_risk_features(g, sc, yh, cut, shift_std=sh))
        E_list.append(err)
        tot_fp += int(((yh == 1) & (g.y_true == 0)).sum())
        tot_k += int(yh.sum())
        tot_fn += int(((yh == 0) & (g.y_true == 1)).sum())
        tot_b += int((1 - yh).sum())

    X_tr = np.vstack(X_list)
    E_tr = np.concatenate(E_list)
    pi_fp = tot_fp / max(1, tot_k)
    pi_fn = tot_fn / max(1, tot_b)

    mu_x = X_tr.mean(axis=0)
    sd_x = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    if E_tr.min() == E_tr.max():
        clf = None
        p_const = float(np.clip(E_tr.mean(), P_CLIP_LO, P_CLIP_HI))
    else:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=0.5, max_iter=150)
        clf.fit((X_tr - mu_x) / sd_x, E_tr)
        p_const = float("nan")

    def predict_p(g: FieldGraph, sc: np.ndarray, yh: np.ndarray, cut: float) -> np.ndarray:
        if clf is None:
            return np.full(g.n, p_const, dtype=float)
        sh = extras[(g.study, g.field)]["shift_std"] if use_shift else None
        Xf = (cell_risk_features(g, sc, yh, cut, shift_std=sh) - mu_x) / sd_x
        return np.clip(clf.predict_proba(Xf)[:, 1], P_CLIP_LO, P_CLIP_HI)

    tr_rhos = []
    for g in tr_fields:
        sc, yh, cut = pred_fn(g)
        err = (yh != g.y_true).astype(np.int8)
        p = predict_p(g, sc, yh, cut)
        tr_rhos.append(dyadic_error_corr(g, err, p))
    rho0 = float(np.median(tr_rhos))

    def eval_field_state(g: FieldGraph) -> dict[str, Any]:
        sc, yh, cut = pred_fn(g)
        err = (yh != g.y_true).astype(np.int8)
        khat = int(yh.sum())
        bhat = g.n - khat
        fp = int(((yh == 1) & (g.y_true == 0)).sum())
        fn = int(((yh == 0) & (g.y_true == 1)).sum())
        if l0_mode == "worst_window":
            s0 = max(fp / max(1, khat), fn / max(1, bhat))
        elif l0_mode == "total_error_window":
            s0 = (fp + fn) / g.n
        elif l0_mode == "size_aware":
            s0 = max(
                (fp - pi_fp * khat) / math.sqrt(max(1, khat)),
                (fn - pi_fn * bhat) / math.sqrt(max(1, bhat)),
            )
        else:
            s0 = float("nan")

        p = predict_p(g, sc, yh, cut)
        w = -np.log(p)
        mu_w = float(np.sum(p * w))
        sig_w = float(math.sqrt(float(np.sum(p * (1.0 - p) * w * w)) + 1.0))
        risk_true = float(np.sum(w * err))
        s1 = (risk_true - mu_w) / sig_w

        rho_true = dyadic_error_corr(g, err, p)
        s2_scale = math.sqrt(min(g.m, 200))
        s2 = s2_scale * abs(rho_true - rho0)
        return {
            "yh": yh,
            "khat": khat,
            "bhat": bhat,
            "fp": fp,
            "fn": fn,
            "p": p,
            "w": w,
            "mu_w": mu_w,
            "sig_w": sig_w,
            "risk_true": risk_true,
            "rho_true": rho_true,
            "s2_scale": s2_scale,
            "s0": s0,
            "s1": s1,
            "s2": s2,
        }

    def patient_matrix(flist: list[FieldGraph]) -> np.ndarray:
        if l0_mode in POOLED_MODES:
            by_pt: dict[str, list[dict[str, Any]]] = {}
            for g in flist:
                by_pt.setdefault(g.patient, []).append(eval_field_state(g))
            rows = [_pooled_scores(items, l0_mode)[:2] for items in by_pt.values()]
            return np.asarray(rows, dtype=float)

        by_pt_max: dict[str, list[float]] = {}
        for g in flist:
            st = eval_field_state(g)
            pid = g.patient
            if pid not in by_pt_max:
                by_pt_max[pid] = [st["s0"], st["s1"], st["s2"]]
            else:
                by_pt_max[pid] = [
                    max(by_pt_max[pid][0], st["s0"]),
                    max(by_pt_max[pid][1], st["s1"]),
                    max(by_pt_max[pid][2], st["s2"]),
                ]
        return np.asarray(list(by_pt_max.values()), dtype=float)

    tr_M = patient_matrix(tr_fields)
    meds = np.median(tr_M, axis=0)
    scales = np.maximum(np.quantile(tr_M, 0.90, axis=0) - meds, 1e-3)

    cal_M = patient_matrix(cal_fields)
    cal_Z = (cal_M - meds) / scales
    q0_solo_z = conformal_quantile(cal_Z[:, 0], alpha=alpha)
    q_joint_z = conformal_quantile(np.max(cal_Z, axis=1), alpha=alpha)

    q0_solo = float(meds[0] + q0_solo_z * scales[0]) if np.isfinite(q0_solo_z) else float("inf")
    q_joint = [float(meds[j] + q_joint_z * scales[j]) if np.isfinite(q_joint_z) else float("inf") for j in range(tr_M.shape[1])]

    return {
        "l0_mode": l0_mode,
        "pi_fp": pi_fp,
        "pi_fn": pi_fn,
        "rho0": rho0,
        "q0_solo": q0_solo,
        "q_joint": q_joint,
        "eval_field_state": eval_field_state,
        "n_cal": len(cal_M),
    }


def _count_budget(q0: float, n: int) -> int:
    return min(n, max(0, int(math.floor(q0 * n + EPS_TOL)))) if np.isfinite(q0) else n


def _total_fraction(bfp: int, bfn: int, b_total: int | None, n: int) -> float:
    return (b_total if b_total is not None else min(n, bfp + bfn)) / n


def window_budgets(cal_obj: dict[str, Any], st: dict[str, Any], tier: str) -> dict[str, Any]:
    """Convert calibrated patient-level quantiles into exact per-window linear budgets."""
    l0_mode = cal_obj["l0_mode"]
    khat, bhat = st["khat"], st["bhat"]
    q0 = cal_obj["q0_solo"] if tier == "L0_solo" else cal_obj["q_joint"][0]
    q1 = cal_obj["q_joint"][1]
    q2 = cal_obj["q_joint"][2]

    b_total = None
    if l0_mode == "total_error_window":
        b_total = _count_budget(q0, khat + bhat)
        bfp, bfn = min(khat, b_total), min(bhat, b_total)
    elif not np.isfinite(q0):
        bfp, bfn = khat, bhat
    elif l0_mode == "worst_window":
        bfp, bfn = _count_budget(q0, khat), _count_budget(q0, bhat)
    elif l0_mode == "size_aware":
        bfp = min(khat, max(0, int(math.floor(cal_obj["pi_fp"] * khat + q0 * math.sqrt(max(1, khat)) + EPS_TOL))))
        bfn = min(bhat, max(0, int(math.floor(cal_obj["pi_fn"] * bhat + q0 * math.sqrt(max(1, bhat)) + EPS_TOL))))
    else:
        raise ValueError(f"window_budgets invalid for {l0_mode}")

    bs: float | None = None
    if tier in ("L1_joint", "L2_joint") and np.isfinite(q1):
        bs = float(st["mu_w"] + q1 * st["sig_w"] + EPS_TOL)

    rho_bounds: tuple[float, float] | None = None
    if tier == "L2_joint" and np.isfinite(q2):
        half_w = q2 / st["s2_scale"]
        rho_bounds = (float(cal_obj["rho0"] - half_w - EPS_TOL), float(cal_obj["rho0"] + half_w + EPS_TOL))

    return {
        "b_fp": bfp,
        "b_fn": bfn,
        "b_total": b_total,
        "w": st["w"] if bs is not None else None,
        "b_s": bs,
        "p": st["p"] if rho_bounds is not None else None,
        "rho_bounds": rho_bounds,
    }


def _greedy_patient_pooled_primal(
    pt_fields: list[FieldGraph],
    a_norm: np.ndarray,
    z_list: list[np.ndarray],
    w_list: list[np.ndarray],
    B_FP_p: int,
    B_FN_p: int,
    B_s_p: float | None,
    B_tot_p: int | None = None,
) -> tuple[float, float]:
    """Greedy feasible witnesses, choosing the best available flip across the whole patient."""
    sizes = np.array([g.n for g in pt_fields])
    offsets = np.r_[0, sizes.cumsum()]
    field = np.repeat(np.arange(len(pt_fields)), sizes)
    z = np.concatenate(z_list)
    weights = np.concatenate(w_list) if B_s_p is not None else None
    n = sizes[field]
    inv_m = 1.0 / np.array([g.m for g in pt_fields])[field]
    a = np.asarray(a_norm)[field]
    dk = 1 - 2 * z.astype(int)
    k0 = np.array([int(y.sum()) for y in z_list])
    edge_gain = np.zeros(len(z), dtype=int)
    signs = []
    for start, g, y in zip(offsets, pt_fields, z_list):
        s = 1 - 2 * (y[g.edges_u] != y[g.edges_v]).astype(int)
        signs.append(s)
        np.add.at(edge_gain, start + g.edges_u, s)
        np.add.at(edge_gain, start + g.edges_v, s)

    max_steps = min(len(z), B_FP_p + B_FN_p)
    if B_tot_p is not None:
        max_steps = min(max_steps, B_tot_p)  # Each move adds exactly one flip.

    def search(sense: int) -> float:
        k, gain = k0.copy(), edge_gain.copy()
        used = np.zeros(len(z), dtype=bool)
        fp = fn = 0
        risk = 0.0
        for _ in range(max_steps):
            # H_mix(k + dk) - H_mix(k), with dk in {-1, +1}.
            dh = 2.0 * (dk * (n - 2 * k[field]) - 1) / (n * (n - 1))
            score = sense * a * (gain * inv_m - dh)
            score[used] = -np.inf
            if fp >= B_FP_p:
                score[z == 1] = -np.inf
            if fn >= B_FN_p:
                score[z == 0] = -np.inf
            if weights is not None:
                score[risk + weights > B_s_p + EPS_TOL] = -np.inf
            i = int(score.argmax())
            if score[i] <= 1e-12:
                break
            used[i] = True
            fp += int(z[i])
            fn += 1 - int(z[i])
            if weights is not None:
                risk += float(weights[i])
            wi = field[i]
            k[wi] += dk[i]
            start = offsets[wi]
            for neighbor, edge in pt_fields[wi].inc[i - start]:
                gain[start + neighbor] -= 2 * signs[wi][edge]
        # Evaluate the actual witness rather than accumulating rounded objective gains.
        return float(sum(aw * mixing_stats(g, y ^ used[start:start + g.n])["D"]
                         for aw, g, y, start in zip(a_norm, pt_fields, z_list, offsets)))

    return search(-1), search(1)


def solve_patient_pooled_bounds(
    pt_fields: list[FieldGraph],
    a_norm: np.ndarray,
    z_list: list[np.ndarray],
    w_list: list[np.ndarray],
    B_FP_p: int,
    B_FN_p: int,
    B_s_p: float | None = None,
    need_tight: bool = True,
    time_limit: float = 2.5,
    B_tot_p: int | None = None,
    mip_rel_gap: float = 1e-3,
    lp_only_if_ni: bool = False,
    lp_ni_mode: str = "edge",
) -> dict[str, Any]:
    """Certified solver (greedy primal -> edge-cut LP dual -> exact combined HiGHS MILP) for patient-pooled budgets."""
    t0 = time.perf_counter()
    d_obs = float(sum(a * mixing_stats(g, z)["D"] for a, g, z in zip(a_norm, pt_fields, z_list)))
    if B_tot_p == 0 or (B_FP_p == 0 and B_FN_p == 0):
        return {
            "L_dual": d_obs, "L_primal": d_obs, "U_primal": d_obs, "U_dual": d_obs,
            "status": classify_status(d_obs, d_obs, d_obs, d_obs), "runtime": time.perf_counter() - t0,
        }

    l_min_exact = float(sum(float(aw) * (-float(g.hmix_table.max())) for aw, g in zip(a_norm, pt_fields)))
    L_dual = l_min_exact
    U_dual = 1.0

    L_primal, U_primal = _greedy_patient_pooled_primal(
        pt_fields, a_norm, z_list, w_list, B_FP_p, B_FN_p, B_s_p, B_tot_p
    )
    L_primal = min(L_primal, d_obs)
    U_primal = max(U_primal, d_obs)
    if (not need_tight) and (L_primal <= 1e-8) and (U_primal >= -1e-8):
        return {
            "L_dual": max(l_min_exact, min(L_dual, L_primal)),
            "L_primal": L_primal,
            "U_primal": U_primal,
            "U_dual": min(1.0, max(U_dual, U_primal)),
            "status": STATUS_NON_ID,
            "runtime": time.perf_counter() - t0,
        }

    # Sound multi-window LP relaxation (knapsack on fast NI path, edge-cut otherwise).
    if lp_only_if_ni and lp_ni_mode == "knapsack" and (L_primal <= 1e-8) and (U_primal >= -1e-8):
        ld_lp, ud_lp = lp_knapsack_dual_bounds(pt_fields, a_norm, z_list, w_list, B_FP_p, B_FN_p, B_s_p, B_tot_p)
    else:
        ld_lp, ud_lp = lp_pooled_edge_cut_bounds(pt_fields, a_norm, z_list, w_list, B_FP_p, B_FN_p, B_s_p, B_tot_p)
    if np.isfinite(ld_lp):
        L_dual = max(L_dual, min(ld_lp, L_primal))
    if np.isfinite(ud_lp):
        U_dual = min(U_dual, max(ud_lp, U_primal))
    if lp_only_if_ni and (L_primal <= 1e-8) and (U_primal >= -1e-8):
        return {
            "L_dual": float(L_dual),
            "L_primal": float(L_primal),
            "U_primal": float(U_primal),
            "U_dual": float(U_dual),
            "status": classify_status(L_dual, L_primal, U_primal, U_dual),
            "runtime": time.perf_counter() - t0,
        }

    x_off, u_off, b_off, t_ranges = [], [], [], []
    cur = 0
    for g in pt_fields:
        x_off.append(cur)
        cur += g.n
    for g in pt_fields:
        u_off.append(cur)
        cur += g.m
    for g, z in zip(pt_fields, z_list):
        kh = int(z.sum())
        bh = g.n - kh
        cap = g.n if B_tot_p is None else B_tot_p
        t_lo = kh - min(kh, B_FP_p, cap)
        t_hi = kh + min(bh, B_FN_p, cap)
        b_off.append(cur)
        t_ranges.append((t_lo, t_hi))
        cur += (t_hi - t_lo + 1)
    n_vars = cur

    integrality = np.zeros(n_vars, dtype=np.int8)
    for wi, g in enumerate(pt_fields):
        integrality[x_off[wi] : x_off[wi] + g.n] = 1
        t_lo, t_hi = t_ranges[wi]
        integrality[b_off[wi] : b_off[wi] + (t_hi - t_lo + 1)] = 1

    c_vec = np.zeros(n_vars, dtype=float)
    const_obj = 0.0
    rows, cols, vals = [], [], []
    lb_c, ub_c = [], []
    r_idx = 0

    def add_row(c_list: list[int], v_list: list[float], lo: float, hi: float) -> None:
        nonlocal r_idx
        rows.extend([r_idx] * len(c_list))
        cols.extend(c_list)
        vals.extend(v_list)
        lb_c.append(lo)
        ub_c.append(hi)
        r_idx += 1

    fp_cols, fp_vals = [], []
    fn_cols, fn_vals = [], []
    l1_cols, l1_vals = [], []

    for wi, (g, aw, z, w_vec) in enumerate(zip(pt_fields, a_norm, z_list, w_list)):
        xo, uo, bo = x_off[wi], u_off[wi], b_off[wi]
        t_lo, t_hi = t_ranges[wi]
        scale_e = float(aw) / g.m
        het_z = (z[g.edges_u] != z[g.edges_v]).astype(int)
        s_ij = 1.0 - 2.0 * het_z
        const_obj += scale_e * float(het_z.sum())
        for e_idx in range(g.m):
            ii = int(g.edges_u[e_idx])
            jj = int(g.edges_v[e_idx])
            sg = float(s_ij[e_idx])
            c_vec[xo + ii] += scale_e * sg
            c_vec[xo + jj] += scale_e * sg
            c_vec[uo + e_idx] += -2.0 * scale_e * sg
            add_row([uo + e_idx, xo + ii], [1.0, -1.0], -np.inf, 0.0)
            add_row([uo + e_idx, xo + jj], [1.0, -1.0], -np.inf, 0.0)
            add_row([uo + e_idx, xo + ii, xo + jj], [1.0, -1.0, -1.0], -1.0, np.inf)

        b_cols = list(range(bo, bo + (t_hi - t_lo + 1)))
        add_row(b_cols, [1.0] * len(b_cols), 1.0, 1.0)
        k_cols = list(b_cols)
        k_vals = [float(t) for t in range(t_lo, t_hi + 1)]
        for i in range(g.n):
            k_cols.append(xo + i)
            k_vals.append(-float(1 - 2 * int(z[i])))
        kh = int(z.sum())
        add_row(k_cols, k_vals, float(kh), float(kh))
        for t_idx, t in enumerate(range(t_lo, t_hi + 1)):
            c_vec[bo + t_idx] = -float(aw) * float(g.hmix_table[t])

        for i in range(g.n):
            if z[i] == 1:
                fp_cols.append(xo + i)
                fp_vals.append(1.0)
            else:
                fn_cols.append(xo + i)
                fn_vals.append(1.0)
            if B_s_p is not None:
                l1_cols.append(xo + i)
                l1_vals.append(float(w_vec[i]))

    if fp_cols:
        add_row(fp_cols, fp_vals, -np.inf, float(B_FP_p))
    if fn_cols:
        add_row(fn_cols, fn_vals, -np.inf, float(B_FN_p))
    if B_tot_p is not None:
        add_row(fp_cols + fn_cols, fp_vals + fn_vals, -np.inf, float(B_tot_p))
    if B_s_p is not None and l1_cols:
        add_row(l1_cols, l1_vals, -np.inf, float(B_s_p))

    A = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    cons = LinearConstraint(A, np.asarray(lb_c, dtype=float), np.asarray(ub_c, dtype=float))
    bnds = Bounds(np.zeros(n_vars), np.ones(n_vars))
    opts = {"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)}

    def eval_sol(x_vec: np.ndarray | None) -> float | None:
        if x_vec is None:
            return None
        xb = np.rint(x_vec).astype(np.int8)
        fp_c = sum(int(xb[x_off[w] : x_off[w] + g.n][z_list[w] == 1].sum()) for w, g in enumerate(pt_fields))
        fn_c = sum(int(xb[x_off[w] : x_off[w] + g.n][z_list[w] == 0].sum()) for w, g in enumerate(pt_fields))
        if fp_c > B_FP_p or fn_c > B_FN_p or (B_tot_p is not None and fp_c + fn_c > B_tot_p):
            return None
        if B_s_p is not None:
            rk = sum(float(np.dot(w_list[w], xb[x_off[w] : x_off[w] + g.n])) for w, g in enumerate(pt_fields))
            if rk > B_s_p + 1e-5:
                return None
        return float(
            sum(
                float(a_norm[w]) * mixing_stats(g, z_list[w] ^ xb[x_off[w] : x_off[w] + g.n])["D"]
                for w, g in enumerate(pt_fields)
            )
        )

    need_min = need_tight or (L_primal > 1e-8)
    need_max = need_tight or (U_primal < -1e-8)

    if need_min:
        res_min = milp(c=c_vec, integrality=integrality, bounds=bnds, constraints=cons, options=opts)
        cand_min = eval_sol(res_min.x)
        if cand_min is not None:
            L_primal = min(L_primal, cand_min)
        raw_d = getattr(res_min, "mip_dual_bound", None)
        if raw_d is not None and np.isfinite(raw_d):
            L_dual = max(L_dual, float(const_obj + raw_d))
        elif res_min.status == 0 and cand_min is not None:
            L_dual = max(L_dual, cand_min)
        L_dual = min(L_dual, L_primal)

    if need_max:
        res_max = milp(c=-c_vec, integrality=integrality, bounds=bnds, constraints=cons, options=opts)
        cand_max = eval_sol(res_max.x)
        if cand_max is not None:
            U_primal = max(U_primal, cand_max)
        raw_u = getattr(res_max, "mip_dual_bound", None)
        if raw_u is not None and np.isfinite(raw_u):
            U_dual = min(U_dual, float(const_obj - raw_u))
        elif res_max.status == 0 and cand_max is not None:
            U_dual = min(U_dual, cand_max)
        U_dual = max(U_dual, U_primal)

    return {
        "L_dual": float(L_dual),
        "L_primal": float(L_primal),
        "U_primal": float(U_primal),
        "U_dual": float(U_dual),
        "status": classify_status(L_dual, L_primal, U_primal, U_dual),
        "runtime": time.perf_counter() - t0,
    }


def precompute_cholesky(
    fields: list[FieldGraph], lam: float = SPATIAL_LAM, ell: float = 20.0,
) -> dict[tuple[str, str], np.ndarray]:
    """Factor each field once. Remove the diagonal jitter's marginal variance inflation."""
    factors = {}
    jitter = 1e-9
    for g in fields:
        d2 = ((g.xy[:, None, :] - g.xy[None, :, :]) ** 2).sum(axis=-1)
        cov = (1.0 - lam) * np.eye(g.n) + lam * np.exp(-d2 / (2.0 * ell * ell))
        L_cov = np.linalg.cholesky(cov + jitter * np.eye(g.n))
        factors[(g.study, g.field)] = L_cov / math.sqrt(1.0 + jitter)
    return factors


def generate_paired_synthetic_scores(
    fields: list[FieldGraph],
    cholesky_map: dict[tuple[str, str], np.ndarray],
    acc: float,
    draw_id: int,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """Share the Gaussian innovations across arms and accuracies, independently by field."""
    mu = float(norm.ppf(acc))
    scores_iid, scores_spatial = {}, {}
    for g in fields:
        key = (g.study, g.field)
        rng = np.random.default_rng(seed(("m3_paired_base", draw_id, g.study, g.field)))
        z_base = rng.standard_normal(g.n)
        signal = mu * (2.0 * g.y_true - 1.0)
        scores_iid[key] = signal + z_base
        scores_spatial[key] = signal + (cholesky_map[key] @ z_base)
    return scores_iid, scores_spatial


def generate_synthetic_scores(
    fields: list[FieldGraph],
    acc: float,
    lam: float = 0.0,
    ell: float = 20.0,
    tag: str = "sim",
) -> dict[tuple[str, str], np.ndarray]:
    """Generate calibrated latent scores with exact marginal single-cell accuracy `acc`."""
    rng = np.random.default_rng(seed(tag))
    mu = float(norm.ppf(acc))
    factors = precompute_cholesky(fields, lam, ell) if lam > 0.0 else {}
    out: dict[tuple[str, str], np.ndarray] = {}
    for g in fields:
        eps = rng.standard_normal(g.n)
        if lam > 0.0:
            eps = factors[(g.study, g.field)] @ eps
        out[(g.study, g.field)] = mu * (2.0 * g.y_true.astype(float) - 1.0) + eps
    return out


def _tiers(mode: str, include_l2: bool) -> tuple[str, ...]:
    return BASE_TIERS + (("L2_joint",) if mode in WINDOW_MODES and include_l2 else ())


def _in_set(cal: dict[str, Any], scores: tuple[float, ...], tier: str) -> bool:
    if tier == "L0_solo":
        return scores[0] <= cal["q0_solo"] + 1e-11
    n = {"L0_joint": 1, "L1_joint": 2, "L2_joint": 3}[tier]
    return all(scores[j] <= cal["q_joint"][j] + 1e-11 for j in range(n))


def verify_repeated_coverage(
    sub_fields: list[FieldGraph],
    extras: dict[tuple[str, str], dict[str, Any]],
    score_fn: Callable[[FieldGraph], np.ndarray],
    rule: str,
    l0_mode: str,
    alpha: float = ALPHA_DEFAULT,
    n_splits: int = 25,
    use_shift: bool = False,
    study_label: str | None = None,
    repeat_id: int = 0,
    include_l2: bool = True,
) -> dict[str, tuple[float, float]]:
    """Repeated random 3-way patient-split Monte Carlo verification of finite-sample conformal coverage."""
    pts = [g.patient for g in sub_fields]
    scope = "shift" if use_shift else "all"
    if study_label is None:
        study_label = sub_fields[0].study if len({g.study for g in sub_fields}) == 1 else "All_112pts"
    tiers = _tiers(l0_mode, include_l2)
    if n_splits == 0:
        return {t: (np.nan, np.nan) for t in tiers}
    cov_lists: dict[str, list[float]] = {t: [] for t in tiers}

    for rep in range(repeat_id, repeat_id + n_splits):
        rng = np.random.default_rng(seed(f"m3_cov_split:{study_label}:{scope}:rep{rep}"))
        tr_p, cal_p, te_p = make_random_3way_split(pts, rng, min_cal=10)
        tr_f = [g for g in sub_fields if g.patient in tr_p]
        cal_f = [g for g in sub_fields if g.patient in cal_p]
        te_f = [g for g in sub_fields if g.patient in te_p]
        cal = fit_split_conformal(tr_f, cal_f, extras, score_fn, rule, l0_mode, alpha=alpha, use_shift=use_shift)

        by_pt: dict[str, list[dict[str, Any]]] = {}
        for g in te_f:
            by_pt.setdefault(g.patient, []).append(cal["eval_field_state"](g))

        c_t = {t: [] for t in tiers}
        for items in by_pt.values():
            if l0_mode in POOLED_MODES:
                scores = _pooled_scores(items, l0_mode)[:2]
            else:
                scores = tuple(max(it[k] for it in items) for k in ("s0", "s1", "s2"))
            for t in tiers:
                c_t[t].append(float(_in_set(cal, scores, t)))
        for t in tiers:
            cov_lists[t].append(float(np.mean(c_t[t])))

    return {t: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(n_splits)) if n_splits > 1 else np.nan)
            for t, v in cov_lists.items()}


def _propagate_nested_envelopes(rows_by_tier: dict[str, dict[str, Any]], has_l2: bool) -> None:
    """Sound nested-set bound propagation across U_L2 <= U_L1 <= U_L0j and U_L0s <= U_L0j.

    Because U_child <= U_parent identically:
      - Any dual bound valid on U_parent is valid on U_child: tighten child dual bounds using parent.
      - Any primal witness feasible in U_child is feasible in U_parent: tighten parent primal bounds using child.
    """
    pairs = [("L0_joint", "L0_solo"), ("L0_joint", "L1_joint")]
    if has_l2:
        pairs.append(("L1_joint", "L2_joint"))

    # Downward dual propagation (parent -> child)
    for par, ch in pairs:
        if par in rows_by_tier and ch in rows_by_tier:
            rp, rc = rows_by_tier[par], rows_by_tier[ch]
            rc["L_dual"] = min(rc["L_primal"], max(rc["L_dual"], rp["L_dual"]))
            rc["U_dual"] = max(rc["U_primal"], min(rc["U_dual"], rp["U_dual"]))

    # Upward primal propagation (child -> parent)
    for par, ch in reversed(pairs):
        if par in rows_by_tier and ch in rows_by_tier:
            rp, rc = rows_by_tier[par], rows_by_tier[ch]
            rp["L_primal"] = min(rp["L_primal"], rc["L_primal"])
            rp["U_primal"] = max(rp["U_primal"], rc["U_primal"])
            rp["L_dual"] = min(rp["L_dual"], rp["L_primal"])
            rp["U_dual"] = max(rp["U_dual"], rp["U_primal"])

    for r in rows_by_tier.values():
        r["status"] = classify_status(r["L_dual"], r["L_primal"], r["U_primal"], r["U_dual"])
        r["status_fine"] = classify_status_fine(r["L_dual"], r["L_primal"], r["U_primal"], r["U_dual"])
        r["width"] = float(r["U_dual"] - r["L_dual"])
        r["primal_width"] = float(r["U_primal"] - r["L_primal"])


def _patient_metadata(
    pt_fields: list[FieldGraph],
    z_list: list[np.ndarray],
    extras: dict[tuple[str, str], dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray]:
    """One copy of the held-out predictions and cell denominators per patient."""
    weights = np.array([extras[(g.study, g.field)]["a_pw"] for g in pt_fields])
    a_norm = weights / weights.sum()
    y, z = np.concatenate([g.y_true for g in pt_fields]), np.concatenate(z_list)
    correct = y == z
    return {
        "cohort": pt_fields[0].study,
        "patient": pt_fields[0].patient,
        "n_fields": len(pt_fields),
        "n_cores": len({g.core for g in pt_fields}),
        "D_true": float(sum(a * extras[(g.study, g.field)]["D_true"] for a, g in zip(a_norm, pt_fields))),
        "D_obs": float(sum(a * mixing_stats(g, yh)["D"] for a, g, yh in zip(a_norm, pt_fields, z_list))),
        "n_cells": len(y),
        "n_correct": int(correct.sum()),
        "n_y1": int((y == 1).sum()),
        "n_tp": int((correct & (y == 1)).sum()),
        "n_y0": int((y == 0).sum()),
        "n_tn": int((correct & (y == 0)).sum()),
        "n_pred1": int(z.sum()),
        "n_degen_fields": sum(int(yh.min() == yh.max()) for yh in z_list),
    }, a_norm


def _cell_metrics(sub: pd.DataFrame) -> dict[str, Any]:
    """Aggregate confusion counts over distinct patients in a single tier and cohort."""
    n = int(sub["n_cells"].sum())
    y1, y0 = int(sub["n_y1"].sum()), int(sub["n_y0"].sum())
    tp, tn = int(sub["n_tp"].sum()), int(sub["n_tn"].sum())
    assert y1 + y0 == n and tp + tn == int(sub["n_correct"].sum())
    return {
        "cell_acc": (tp + tn) / n,
        "bal_acc": 0.5 * (tp / y1 + tn / y0) if y1 and y0 else np.nan,
        "pred_T_frac": float(sub["n_pred1"].sum() / n),
        "degen_fields": int(sub["n_degen_fields"].sum()),
    }


def _pooled_plans(
    cal: dict[str, Any], pt_f: list[FieldGraph], pt_s: list[dict[str, Any]], a_norm: np.ndarray,
    pooled_tasks: dict, pooled_n_max: int, lp_ni_pooled_n: int = 999999, lp_ni_mode: str = "edge",
) -> dict[str, dict[str, Any]]:
    k_p = sum(st["khat"] for st in pt_s)
    b_p = sum(st["bhat"] for st in pt_s)
    n_tot_p = k_p + b_p
    m0, m1, mu_p, sig_p = _pooled_scores(pt_s, cal["l0_mode"])
    sum_w_p = sum(float(st["w"].sum()) for st in pt_s)
    pooled_tight_flag = n_tot_p <= pooled_n_max
    lp_only_ni = n_tot_p > lp_ni_pooled_n
    plans = {}
    for tier in BASE_TIERS:
        q0 = cal["q0_solo"] if tier == "L0_solo" else cal["q_joint"][0]
        q1 = cal["q_joint"][1]
        B_tot_p = None
        if cal["l0_mode"] == "total_error_pooled":
            B_tot_p = _count_budget(q0, n_tot_p)
            B_FP_p, B_FN_p = min(k_p, B_tot_p), min(b_p, B_tot_p)
        else:
            B_FP_p, B_FN_p = _count_budget(q0, k_p), _count_budget(q0, b_p)
        bs_p = float(mu_p + q1 * sig_p + EPS_TOL) if tier == "L1_joint" and np.isfinite(q1) else None
        sig = (pt_f[0].patient, B_FP_p, B_FN_p, B_tot_p, bs_p)
        if sig not in pooled_tasks:
            pooled_tasks[sig] = {
                "key": sig, "field_keys": [(g.study, g.field) for g in pt_f],
                "a_norm": a_norm, "z_list": [st["yh"] for st in pt_s], "w_list": [st["w"] for st in pt_s],
                "B_FP_p": B_FP_p, "B_FN_p": B_FN_p, "B_tot_p": B_tot_p, "B_s_p": bs_p,
                "need_tight": pooled_tight_flag, "lp_only_if_ni": lp_only_ni, "lp_ni_mode": lp_ni_mode,
            }
        in_set = _in_set(cal, (m0, m1), tier)
        plans[tier] = {
            "refs": [(sig, 1.0, in_set)],
            "true_in_set": int(in_set),
            "bfp_frac": B_FP_p / max(1, k_p),
            "bfn_frac": B_FN_p / max(1, b_p),
            "btot_frac": _total_fraction(B_FP_p, B_FN_p, B_tot_p, n_tot_p),
            "l1_frac": bs_p / max(sum_w_p, 1e-9) if bs_p is not None else np.nan,
            "rho_width": np.nan,
        }
    return plans


def _window_plans(
    cal: dict[str, Any], pt_f: list[FieldGraph], pt_s: list[dict[str, Any]], a_norm: np.ndarray,
    win_tasks: dict, tight_n_max: int, fi: int, tiers: tuple[str, ...], force_tight: bool,
    lp_ni_n_min: int = 999999, lp_ni_mode: str = "edge",
) -> dict[str, dict[str, Any]]:
    # Decide effort once per window, independently of the tier being compared.
    win_tight_flag = {}
    win_lp_ni = {}
    for g, st in zip(pt_f, pt_s):
        b = window_budgets(cal, st, "L1_joint")
        bfp_f1 = b["b_fp"] / max(1, st["khat"])
        bfn_f1 = b["b_fn"] / max(1, st["bhat"])
        btot_f1 = _total_fraction(b["b_fp"], b["b_fn"], b["b_total"], g.n)
        l1_f1 = b["b_s"] / max(float(st["w"].sum()), 1e-9) if b["b_s"] is not None else 1.0
        all_sat = bfp_f1 >= 0.95 and bfn_f1 >= 0.95 and btot_f1 >= 0.95 and l1_f1 >= 0.90
        win_tight_flag[g.study, g.field] = g.n <= tight_n_max and (force_tight or not all_sat)
        win_lp_ni[g.study, g.field] = g.n > lp_ni_n_min

    plans = {}
    for tier in tiers:
        refs = []
        bfp_fr, bfn_fr, btot_fr, l1_fr, rho_ws = [], [], [], [], []
        for a, g, st in zip(a_norm, pt_f, pt_s):
            b = window_budgets(cal, st, tier)
            bfp_fr.append(b["b_fp"] / max(1, st["khat"]))
            bfn_fr.append(b["b_fn"] / max(1, st["bhat"]))
            btot_fr.append(_total_fraction(b["b_fp"], b["b_fn"], b["b_total"], g.n))
            if b["b_s"] is not None:
                l1_fr.append(b["b_s"] / max(float(st["w"].sum()), 1e-9))
            if b["rho_bounds"] is not None:
                rho_ws.append(b["rho_bounds"][1] - b["rho_bounds"][0])
            sig = (g.study, g.field, fi, b["b_fp"], b["b_fn"], b["b_total"], b["b_s"], b["rho_bounds"])
            if sig not in win_tasks:
                win_tasks[sig] = {
                    "key": sig, "study": g.study, "field": g.field, "z": st["yh"], **b,
                    "need_tight": win_tight_flag[g.study, g.field],
                    "lp_only_if_ni": win_lp_ni[g.study, g.field],
                    "lp_ni_mode": lp_ni_mode,
                    "seed_offset": fi * 10,
                }
            in_set = _in_set(cal, (st["s0"], st["s1"], st["s2"]), tier)
            refs.append((sig, float(a), in_set))
        plans[tier] = {
            "refs": refs,
            "true_in_set": int(all(inside for _, _, inside in refs)),
            "bfp_frac": float(np.median(bfp_fr)),
            "bfn_frac": float(np.median(bfn_fr)),
            "btot_frac": float(np.median(btot_fr)),
            "l1_frac": float(np.median(l1_fr)) if l1_fr else np.nan,
            "rho_width": float(np.median(rho_ws)) if rho_ws else np.nan,
        }
    return plans


def _patient_bounds(refs: list, results: dict) -> tuple[float, ...]:
    return tuple(sum(a * results[sig][k] for sig, a, _ in refs) for k in BOUND_KEYS)


def _solve_two_pass(
    tasks: dict, pt_meta: list[dict[str, Any]], pooled: bool, pool: ProcessPoolExecutor | None, time_limit: float,
) -> dict:
    worker = _worker_solve_pooled if pooled else _worker_solve_window

    def solve(batch):
        return pool.map(worker, batch, chunksize=1) if pool is not None else map(worker, batch)

    first = (dict(t, time_limit=time_limit, mip_rel_gap=1e-3) for t in tasks.values())
    results = {r["key"]: r for r in solve(first)}
    undecided = {
        pm["patient"] for pm in pt_meta
        if classify_status(*_patient_bounds(pm["refs"], results)) == STATUS_UNDECIDED
    }
    if not undecided:
        return results

    # Escalate any non-optimal task belonging to an undecided patient, solving identical tasks once.
    retry = {
        sig for pm in pt_meta if pm["patient"] in undecided for sig, _, _ in pm["refs"]
        if (not tasks[sig]["need_tight"])
        or ((results[sig]["U_dual"] - results[sig]["U_primal"]) + (results[sig]["L_primal"] - results[sig]["L_dual"]) > 1e-7)
    }
    second = (dict(t, need_tight=True, lp_only_if_ni=False, time_limit=max(6.0, time_limit), mip_rel_gap=1e-5)
              for sig, t in tasks.items() if sig in retry)
    for new in solve(second):
        old = results[new["key"]]
        if not new.get("infeasible") and not old.get("infeasible"):
            # A second time-limited solve can lose an incumbent or a stronger dual bound.
            for k, combine in zip(BOUND_KEYS, (np.fmax, np.fmin, np.fmax, np.fmin)):
                new[k] = float(combine(old[k], new[k]))
            new["L_dual"] = min(new["L_dual"], new["L_primal"])
            new["U_dual"] = max(new["U_dual"], new["U_primal"])
            new["status"] = classify_status(*(new[k] for k in BOUND_KEYS))
        results[new["key"]] = new
    return results


def _false_cert(status: str, truth: float) -> int:
    return int((status == STATUS_MIXED and truth <= EPS_TOL)
               or (status == STATUS_SEGREGATED and truth >= -EPS_TOL))


def run_config(
    sub_fields: list[FieldGraph],
    extras: dict[tuple[str, str], dict[str, Any]],
    score_fn: Callable[[FieldGraph], np.ndarray],
    study_label: str,
    model_label: str,
    rule: str,
    l0_mode: str,
    pool: ProcessPoolExecutor | None = None,
    alpha: float = ALPHA_DEFAULT,
    use_shift: bool = False,
    tight_n_max: int = 9999,
    time_limit: float = 1.2,
    run_cov_splits: int = 25,
    include_l2: bool = True,
    pooled_n_max: int = 999999,
    repeat_id: int = 0,
    lp_ni_n_min: int = 999999,
    lp_ni_pooled_n: int = 999999,
    lp_ni_mode: str = "edge",
    *,
    cov_splits: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit, calibrate and certify on disjoint patients. L2 is a sensitivity tier."""
    if l0_mode not in BUDGET_MODES:
        raise ValueError(f"Unknown budget mode: {l0_mode}")
    if pool is None:
        _init_worker(sub_fields)
    if cov_splits is not None:  # v1 keyword
        run_cov_splits = cov_splits
    splits = _locked_splits(sub_fields, study_label, use_shift, repeat_id)
    tiers = _tiers(l0_mode, include_l2)
    pooled = l0_mode in POOLED_MODES
    force_tight = (l0_mode == "total_error_window" or model_label == "actual_T"
                   or (model_label == "vm_CD3" and rule == "youden_raw")
                   or model_label.startswith(("sim_95_", "sim_98_")))
    cov_rep = verify_repeated_coverage(
        sub_fields, extras, score_fn, rule, l0_mode, alpha=alpha, n_splits=run_cov_splits,
        use_shift=use_shift, study_label=study_label, repeat_id=repeat_id, include_l2=include_l2,
    ) if run_cov_splits else {}

    tasks, pt_meta = {}, []
    for fi, (tr_p, cal_p, te_p) in enumerate(splits):
        tr_f = [g for g in sub_fields if g.patient in tr_p]
        cal_f = [g for g in sub_fields if g.patient in cal_p]
        # Keep the joint score definition fixed when omitting the L2 solve in paired draws.
        cal = fit_split_conformal(tr_f, cal_f, extras, score_fn, rule, l0_mode, alpha=alpha, use_shift=use_shift)
        te_by_pt: dict[str, list[FieldGraph]] = {}
        for g in sub_fields:
            if g.patient in te_p:
                te_by_pt.setdefault(g.patient, []).append(g)
        for pt_f in te_by_pt.values():
            pt_s = [cal["eval_field_state"](g) for g in pt_f]
            meta, a_norm = _patient_metadata(pt_f, [st["yh"] for st in pt_s], extras)
            if pooled:
                plans = _pooled_plans(cal, pt_f, pt_s, a_norm, tasks, pooled_n_max, lp_ni_pooled_n=lp_ni_pooled_n, lp_ni_mode=lp_ni_mode)
            else:
                plans = _window_plans(cal, pt_f, pt_s, a_norm, tasks, tight_n_max, fi, tiers, force_tight, lp_ni_n_min=lp_ni_n_min, lp_ni_mode=lp_ni_mode)
            for tier, plan in plans.items():
                pt_meta.append({
                    "study": study_label, "model": model_label, "rule": rule, "budget_mode": l0_mode,
                    "tier": tier, "fold": fi, "repeat_id": repeat_id, "scope": "shift" if use_shift else "all",
                    **meta, **plan,
                })

    results = _solve_two_pass(tasks, pt_meta, pooled, pool, time_limit)
    by_patient: dict[str, dict[str, dict[str, Any]]] = {}
    field_rows: dict[str, list[dict[str, Any]]] = {t: [] for t in tiers}
    for pm in pt_meta:
        refs = pm.pop("refs")
        tier, pid = pm["tier"], pm["patient"]
        if not pooled:
            for sig, a, inside in refs:
                task, res = tasks[sig], results[sig]
                key = (task["study"], task["field"])
                truth = extras[key]["D_true"]
                if inside:
                    assert not res["infeasible"] and res["L_dual"] - 1e-6 <= truth <= res["U_dual"] + 1e-6, (
                        "Window soundness violation", key, tier, truth, res
                    )
                field_rows[tier].append({
                    "patient": pid, "a_pw": a,
                    "certified": int(res["status"] in (STATUS_MIXED, STATUS_SEGREGATED)),
                    "false_cert": _false_cert(res["status"], truth),
                    "undecided": int(res["status"] == STATUS_UNDECIDED),
                })
        bounds = _patient_bounds(refs, results)
        pm.update(zip(BOUND_KEYS, bounds))
        pm["status"] = classify_status(*bounds)
        pm["status_fine"] = classify_status_fine(*bounds)
        by_patient.setdefault(pid, {})[tier] = pm

    for pid, tdict in by_patient.items():
        assert set(tdict) == set(tiers)
        _propagate_nested_envelopes(tdict, has_l2="L2_joint" in tiers)
        for tier, row in tdict.items():
            d = row["D_true"]
            row["true_in_interval"] = int(row["L_dual"] - 1e-6 <= d <= row["U_dual"] + 1e-6)
            row["certified"] = int(row["status"] in (STATUS_MIXED, STATUS_SEGREGATED))
            row["false_cert"] = _false_cert(row["status"], d)
            if row["true_in_set"]:
                assert row["true_in_interval"] and not row["false_cert"], (
                    "Patient soundness violation", study_label, model_label, pid, tier, d, row
                )
    assert len(by_patient) == len({g.patient for g in sub_fields})
    return _summarize_patients(pd.DataFrame(pt_meta), study_label, cov_rep, field_rows), pt_meta


def _summarize_patients(
    pdf: pd.DataFrame, study: str, cov_rep: dict | None = None, field_rows: dict | None = None,
) -> list[dict[str, Any]]:
    """The pooled and cohort-specific tables use the same patient denominators and status rules."""
    first = pdf.iloc[0]
    model, rule, mode = first["model"], first["rule"], first["budget_mode"]
    tag = f"m3_ci:{study}:{model}:{rule}:{mode}"
    widths = pdf.groupby("tier")[["width", "primal_width"]].mean()
    summary_rows = []
    for tier, sub in pdf.groupby("tier", sort=False):
        n_pt = len(sub)
        assert n_pt == sub["patient"].nunique()
        n_cert, n_fcert = int(sub["certified"].sum()), int(sub["false_cert"].sum())
        conditional = float(n_fcert / n_cert) if n_cert else np.nan
        counts = sub["status_fine"].value_counts()
        fine = {
            "cert_mixed_pt": int(counts.get(STATUS_MIXED, 0)),
            "cert_seg_pt": int(counts.get(STATUS_SEGREGATED, 0)),
            "strict_opposite_ni_pt": int(counts.get(STATUS_STRICT_OPPOSITE_NI, 0)),
            "zero_touch_one_sided_pt": int(counts.get(STATUS_ZERO_TOUCH_ONE_SIDED, 0)),
            "pinned_zero_pt": int(counts.get(STATUS_PINNED_ZERO, 0)),
            "undecided_pt": int(counts.get(STATUS_UNDECIDED, 0)),
        }
        non_id = fine["strict_opposite_ni_pt"] + fine["zero_touch_one_sided_pt"] + fine["pinned_zero_pt"]
        assert sum(fine.values()) == n_pt and non_id == int((sub["status"] == STATUS_NON_ID).sum())
        assert fine["cert_mixed_pt"] + fine["cert_seg_pt"] == n_cert
        w_m, w_lo, w_hi = ci(sub["width"].to_numpy(), tag=f"{tag}:{tier}:width")
        pw_m = float(sub["primal_width"].mean())
        fc_m = fc_lo = fc_hi = np.nan
        f_undec = f_fcert = 0 if field_rows is not None else np.nan
        if field_rows and field_rows[tier]:
            fdf = pd.DataFrame(field_rows[tier])
            fcert = (fdf["a_pw"] * fdf["certified"]).groupby(fdf["patient"]).sum()
            fc_m, fc_lo, fc_hi = ci(fcert.to_numpy(), tag=f"{tag}:{tier}:fcert")
            f_undec, f_fcert = int(fdf["undecided"].sum()), int(fdf["false_cert"].sum())
        c_rep_m, c_rep_se = (cov_rep or {}).get(tier, (np.nan, np.nan))
        summary_rows.append({
            "study": study, "model": model, "rule": rule, "budget_mode": mode, "tier": tier,
            "n_patients": n_pt, "n_fields": int(sub["n_fields"].sum()), **_cell_metrics(sub),
            "cov_set_pt": float(sub["true_in_set"].mean()),
            "cov_interval_pt": float(sub["true_in_interval"].mean()),
            "cov_rep_mean": c_rep_m, "cov_rep_se": c_rep_se,
            "cert_rate_pt": n_cert / n_pt, **fine, "non_id_pt": non_id,
            "false_cert_count_pt": n_fcert, "false_cert_rate_given_cert_pt": conditional,
            "false_cert_rate_cond": conditional, "false_cert_rate_all_pt": n_fcert / n_pt,
            "cert_rate_field": fc_m, "cert_rate_field_lo": fc_lo, "cert_rate_field_hi": fc_hi,
            "false_cert_fields": f_fcert, "undecided_fields": f_undec,
            "mean_width_pt": w_m, "width_lo_pt": w_lo, "width_hi_pt": w_hi,
            "mean_primal_width_pt": pw_m,
            "dual_primal_gap_pt": w_m - pw_m,
            "dual_primal_ratio_pt": w_m / pw_m if pw_m > 1e-12 else np.nan,
            "width_red_vs_L0j": float(widths.at["L0_joint", "width"] - w_m),
            "width_red_vs_L0s": float(widths.at["L0_solo", "width"] - w_m),
            "primal_width_red_vs_L0j": float(widths.at["L0_joint", "primal_width"] - pw_m),
            "primal_width_red_vs_L0s": float(widths.at["L0_solo", "primal_width"] - pw_m),
            "med_Bfp_frac": float(sub["bfp_frac"].median()),
            "med_Bfn_frac": float(sub["bfn_frac"].median()),
            "med_Btot_frac": float(sub["btot_frac"].median()),
            "med_L1_frac": float(sub["l1_frac"].median()) if sub["l1_frac"].notna().any() else np.nan,
            "med_rho_width": float(sub["rho_width"].median()) if sub["rho_width"].notna().any() else np.nan,
        })
    return summary_rows


def run_real_suite(fields, extras, pool, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_specs = (
        ("vm_CD3", "all", lambda g: g.scores["vm_CD3"],
         ["youden_raw", "youden_z", "half_count"], list(BUDGET_MODES), False),
        ("projected_T", "all", lambda g: g.scores["projected_T"],
         ["youden_raw", "half_count"], list(WINDOW_MODES), False),
        ("actual_T", "all", lambda g: extras[(g.study, g.field)]["actual_T_log"],
         ["youden_raw", "youden_z", "half_count"], list(BUDGET_MODES), False),
        ("vm_CD3_shift", "shift", lambda g: g.scores["vm_CD3"],
         ["youden_raw", "half_count"], ["size_aware", "total_error_window"], True),
    )
    real_summaries, real_patients = [], []
    for study in STUDIES:
        study_fields = [g for g in fields if g.study == study]
        for model, scope, sfn, model_rules, modes, use_shift in real_specs:
            sub = [g for g in study_fields if scope == "all" or extras[(g.study, g.field)]["has_shift"]]
            if len({g.patient for g in sub}) < 15:
                continue
            for rule in model_rules:
                headline = rule == "youden_raw" and model in ("actual_T", "vm_CD3")
                limit = args.time_limit if headline else args.secondary_time_limit
                lp_win = 999999 if headline else args.secondary_lp_ni_n
                lp_pool = 999999 if headline else args.secondary_lp_ni_pooled_n
                lp_w_mode = "edge"
                lp_p_mode = "edge"
                for mode in modes:
                    sr, pr = run_config(
                        sub, extras, sfn, study, model, rule, mode, pool=pool, use_shift=use_shift,
                        time_limit=limit, tight_n_max=args.tight_n_max, pooled_n_max=args.pooled_n_max,
                        lp_ni_n_min=lp_win, lp_ni_pooled_n=lp_pool,
                        lp_ni_mode=lp_p_mode if mode in POOLED_MODES else lp_w_mode,
                    )
                    real_summaries.extend(sr)
                    real_patients.extend(pr)
                    _print_result(sr, f"[REAL] {study} {model} {rule} {mode}")
        verify_split_invariance(real_patients)
        summary_df, patient_df = pd.DataFrame(real_summaries), pd.DataFrame(real_patients)
        summary_df.to_csv(RESULTS / "m3_conformal_summary.csv", index=False)
        patient_df.to_csv(RESULTS / "m3_conformal_patients.csv.gz", index=False)
    return summary_df, patient_df


def _print_result(rows: list[dict[str, Any]], label: str) -> None:
    r = next(row for row in rows if row["tier"] == "L1_joint")
    print(f"{label} L1_joint acc={r['cell_acc']:.4f} cov={r['cov_set_pt']:.4f} "
          f"C={r['cert_rate_pt']:.4f} W={r['mean_width_pt']:.5f}/{r['mean_primal_width_pt']:.5f} "
          f"false={r['false_cert_count_pt']} undecided={r['undecided_pt']}", flush=True)


def _synthetic_draw(
    fields, extras, scores, pool, args, acc, draw_id, modes, *,
    time_limit, run_cov_splits, include_l2, by_cohort=False, bench=False,
    lp_ni_n_min: int = 999999, lp_ni_pooled_n: int = 999999, lp_ni_mode: str = "edge",
    lp_ni_pooled_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Run the two arms from one set of innovations on the same 112 held-out patients."""
    summaries, draw_patients = [], []
    for mode in modes:
        start = time.perf_counter()
        eff_lp_mode = (lp_ni_pooled_mode or lp_ni_mode) if mode in POOLED_MODES else lp_ni_mode
        for arm, score_map in zip(("iid", "spatial_corr"), scores):
            model = f"sim_{int(round(100 * acc))}_{arm}"
            metadata = {"target_acc": acc, "error_structure": arm, "draw_id": draw_id,
                        "spatial_lam": SPATIAL_LAM if arm == "spatial_corr" else 0.0}
            sr, pr = run_config(
                fields, extras, lambda g, sm=score_map: sm[(g.study, g.field)],
                "All_112pts", model, "youden_raw", mode, pool=pool, time_limit=time_limit,
                tight_n_max=args.tight_n_max, pooled_n_max=args.pooled_n_max,
                run_cov_splits=run_cov_splits, include_l2=include_l2,
                lp_ni_n_min=lp_ni_n_min, lp_ni_pooled_n=lp_ni_pooled_n, lp_ni_mode=eff_lp_mode,
            )
            assert {r["tier"] for r in sr} == set(_tiers(mode, include_l2))
            assert all(r["n_patients"] == 112 for r in sr)
            if by_cohort:
                pdf_t = pd.DataFrame(pr)
                assert pdf_t.loc[pdf_t["tier"] == "L1_joint", "n_cells"].sum() == 43860
                for cohort in STUDIES:
                    sr.extend(_summarize_patients(pdf_t[pdf_t["cohort"] == cohort], study=cohort))
            for r in sr + pr:
                r.update(metadata)
            summaries.extend(sr)
            draw_patients.extend(pr)
        if bench:
            elapsed = time.perf_counter() - start
            print(f"[BENCH] acc={acc:.2f} mode={mode} both_arms={elapsed:.6f}s "
                  f"projected_30={30 * elapsed:.2f}s", flush=True)
    verify_split_invariance(draw_patients)
    return summaries


def run_tiers_suite(fields, extras, cholesky_map, pool, args) -> pd.DataFrame:
    summaries = []
    for acc in (0.85, 0.90, 0.95, 0.98):
        scores = generate_paired_synthetic_scores(fields, cholesky_map, acc, draw_id=0)
        rows = _synthetic_draw(
            fields, extras, scores, pool, args, acc, 0, BUDGET_MODES,
            time_limit=args.time_limit if acc >= 0.95 else args.secondary_time_limit,
            run_cov_splits=25, include_l2=True, by_cohort=True,
            lp_ni_n_min=999999 if acc >= 0.95 else args.secondary_lp_ni_n,
            lp_ni_pooled_n=999999 if acc >= 0.95 else args.secondary_lp_ni_pooled_n,
        )
        summaries.extend(rows)
        tiers_df = pd.DataFrame(summaries)
        tiers_df.to_csv(RESULTS / "m3_accuracy_tiers.csv", index=False)
        print(f"[TIERS] acc={acc:.2f} draw=0 rows={len(rows)}", flush=True)
    return tiers_df


def _paired_draw_rows(summaries: list[dict[str, Any]], n_draws: int) -> list[dict[str, Any]]:
    pairs = {}
    for r in summaries:
        key = (r["target_acc"], r["draw_id"], r["budget_mode"], r["tier"])
        arms = pairs.setdefault(key, {})
        assert r["study"] == "All_112pts" and r["error_structure"] not in arms
        arms[r["error_structure"]] = r

    metrics = {
        "C": "cert_rate_pt", "W_dual": "mean_width_pt", "W_primal": "mean_primal_width_pt",
        "dual_primal_gap": "dual_primal_gap_pt", "cov_set": "cov_set_pt", "cov_interval": "cov_interval_pt",
        "fcert": "false_cert_count_pt", "undecided": "undecided_pt", "cell_acc": "cell_acc",
        "strict_opp_ni": "strict_opposite_ni_pt", "zero_touch": "zero_touch_one_sided_pt",
        "pinned_zero": "pinned_zero_pt",
    }
    rows = []
    for (acc, draw_id, mode, tier), arms in pairs.items():
        row = {
            "row_type": "draw", "draw_id": draw_id, "n_draws": n_draws, "target_acc": acc,
            "study": "All_112pts", "n_patients": 112, "rule": "youden_raw", "budget_mode": mode, "tier": tier,
        }
        for suffix, r in (("iid", arms["iid"]), ("spatial", arms["spatial_corr"])):
            assert r["n_patients"] == 112
            row.update({f"{name}_{suffix}": r[col] for name, col in metrics.items()})
            row[f"n_cert_{suffix}"] = r["cert_mixed_pt"] + r["cert_seg_pt"]
        for name in ("C", "n_cert", "W_dual", "W_primal"):
            row[f"delta_{name}"] = row[f"{name}_spatial"] - row[f"{name}_iid"]
        row["cert_ratio_spatial_over_iid"] = row["C_spatial"] / row["C_iid"] if row["C_iid"] else np.nan
        rows.append(row)
    return rows


def _paired_summary_rows(draws: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Inference is across paired draws, counting each realization once."""
    keys = ["target_acc", "study", "n_patients", "rule", "budget_mode", "tier"]
    rows = []
    for key, sub in pd.DataFrame(draws).groupby(keys, sort=False):
        assert sorted(sub["draw_id"]) == list(range(len(sub)))
        row = dict(zip(keys, key))
        row.update(row_type="summary", draw_id=-1, n_draws=len(sub))
        for name in ("delta_C", "delta_W_dual", "delta_W_primal"):
            values = sub[name].to_numpy(dtype=float)
            assert np.isfinite(values).all(), f"Missing paired delta: {key}, {name}"
            q25, med, q75 = np.quantile(values, [0.25, 0.50, 0.75])
            tag = ("m3_paired", key, name)
            mean, lo, hi = ci(values, tag=(tag, "ci"))
            signs = sign_test(values)
            row[f"{name}_mean"] = mean
            row[f"{name}_median"] = med
            row[f"{name}_q25"] = q25
            row[f"{name}_q75"] = q75
            row[f"{name}_iqr"] = q75 - q25
            row[f"{name}_ci_lo"] = lo
            row[f"{name}_ci_hi"] = hi
            row[f"{name}_n_pos"] = signs["positive"]
            row[f"{name}_n_neg"] = signs["negative"]
            row[f"{name}_n_zero"] = signs["zero"]
            row[f"{name}_sign_p"] = signs["p_sign"]
            row[f"{name}_flip_p"] = flip(values, tag=(tag, "flip"))
        for name in ("C_iid", "C_spatial", "cert_ratio_spatial_over_iid"):
            values = sub[name].dropna().to_numpy(dtype=float)
            q25, med, q75 = np.quantile(values, [0.25, 0.50, 0.75]) if len(values) else (np.nan,) * 3
            row[f"{name}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{name}_median"] = med
            row[f"{name}_iqr"] = q75 - q25
        row["cert_ratio_n_defined"] = int(sub["cert_ratio_spatial_over_iid"].notna().sum())
        for arm in ("iid", "spatial"):
            for name in ("W_dual", "W_primal", "dual_primal_gap", "cov_set", "cov_interval", "cell_acc"):
                row[f"{name}_{arm}_mean"] = float(sub[f"{name}_{arm}"].mean())
            for name in ("fcert", "undecided"):
                row[f"total_{name}_{arm}"] = int(sub[f"{name}_{arm}"].sum())
        row["cert_ratio_spatial_over_iid"] = (
            row["C_spatial_mean"] / row["C_iid_mean"] if row["C_iid_mean"] > 1e-12 else np.nan
        )
        rows.append(row)
    return rows


def _run_paired_draw(fields, extras, cholesky_map, pool, args, acc, draw_id, *, bench=False):
    scores = generate_paired_synthetic_scores(fields, cholesky_map, acc, draw_id)
    summaries = _synthetic_draw(
        fields, extras, scores, pool, args, acc, draw_id, args.paired_modes.split(","),
        time_limit=args.paired_time_limit, run_cov_splits=0, include_l2=args.paired_include_l2, bench=bench,
        lp_ni_n_min=args.paired_lp_ni_n, lp_ni_pooled_n=args.paired_lp_ni_pooled_n,
        lp_ni_mode=args.paired_lp_ni_mode, lp_ni_pooled_mode=args.paired_pooled_lp_mode,
    )
    if bench:
        for mode in args.paired_modes.split(","):
            for arm in ("iid", "spatial_corr"):
                r = next(x for x in summaries if x["budget_mode"] == mode and x["error_structure"] == arm and x["tier"] == "L1_joint")
                nc = r["cert_mixed_pt"] + r["cert_seg_pt"]
                print(f"  [BENCH-DETAIL] acc={acc:.2f} {mode:18s} {arm:12s} L1: C={nc:2d}/112 W_d={r['mean_width_pt']:.4f} W_p={r['mean_primal_width_pt']:.4f} ratio={r['dual_primal_ratio_pt']:.2f}x U={r['undecided_pt']}", flush=True)
    return _paired_draw_rows(summaries, 1 if bench else args.paired_draws)


def run_paired_delta_suite(fields, extras, cholesky_map, pool, args) -> pd.DataFrame:
    draws = []
    for acc in (0.95, 0.98):
        for draw_id in range(args.paired_draws):
            draws.extend(_run_paired_draw(fields, extras, cholesky_map, pool, args, acc, draw_id))
            if (draw_id + 1) % 5 == 0 or draw_id + 1 == args.paired_draws:
                paired_df = pd.DataFrame(draws + _paired_summary_rows(draws))
                paired_df.to_csv(RESULTS / "m3_paired_delta.csv", index=False)
            print(f"[PAIRED] acc={acc:.2f} draw={draw_id + 1}/{args.paired_draws}", flush=True)
    return paired_df


def _check_status_and_pooling(orion: list[FieldGraph]) -> None:
    cases = (
        ((0.01, 0.02, 0.03, 0.04), STATUS_MIXED),
        ((-0.04, -0.03, -0.02, -0.01), STATUS_SEGREGATED),
        ((0.0, 0.0, 0.0, 0.0), STATUS_PINNED_ZERO),
        ((-0.3, -0.1, 0.1, 0.2), STATUS_STRICT_OPPOSITE_NI),
        ((-0.3, -0.1, 0.0, 0.2), STATUS_ZERO_TOUCH_ONE_SIDED),
        ((-0.3, 0.1, 0.2, 0.3), STATUS_UNDECIDED),
    )
    for bounds, expected in cases:
        assert classify_status_fine(*bounds) == expected
        assert classify_status(*bounds) == (STATUS_NON_ID if expected in NON_ID_FINE else expected)
    print("PASS fine status: 6/6", flush=True)

    g = next(g for g in orion if g.field == "0a1d722dc625")
    assert g.n == 6 and -float(g.hmix_table.max()) == -0.60
    z, w = g.y_true, np.ones(g.n)
    opts = dict(B_FP_p=g.n, B_FN_p=g.n)
    single = ([g], np.ones(1), [z], [w])
    free = solve_patient_pooled_bounds(*single, **opts, need_tight=False, B_tot_p=None)
    assert abs(free["L_dual"] + 0.60) < 1e-9 and free["L_dual"] <= free["L_primal"] + 1e-9
    zero = solve_patient_pooled_bounds(*single, **opts, B_tot_p=0)
    obs = mixing_stats(g, z)["D"]
    assert all(zero[k] == obs for k in BOUND_KEYS)

    # Enumerate all 64 masks independently of the pooled MILP.
    masks = ((np.arange(1 << g.n)[:, None] >> np.arange(g.n)) & 1).astype(np.int8)
    values = np.array([mixing_stats(g, z ^ mask)["D"] for mask in masks])
    for budget in (None, 2):
        result = solve_patient_pooled_bounds(*single, **opts, B_tot_p=budget, mip_rel_gap=1e-9)
        feasible = values if budget is None else values[masks.sum(axis=1) <= budget]
        np.testing.assert_allclose([result[k] for k in BOUND_KEYS],
                                   [feasible.min()] * 2 + [feasible.max()] * 2, rtol=0, atol=1e-8)
        window = solve_bounds(g, z, b_fp=g.n, b_fn=g.n, b_total=budget,
                              need_tight_bounds=True, mip_rel_gap=1e-9, time_limit=1.2)
        np.testing.assert_allclose([getattr(window, k) for k in BOUND_KEYS],
                                   [feasible.min()] * 2 + [feasible.max()] * 2, rtol=0, atol=1e-8)
        assert free["L_dual"] <= result["L_dual"] + 1e-8 <= obs + 2e-8
        assert obs <= result["U_dual"] + 1e-8 <= free["U_dual"] + 2e-8

    # Two copies of the graph make the difference between one shared flip and one per field testable.
    weights = np.array([0.5, 0.5])
    pair = ([g, g], weights, [z, z], [w, w])
    feasible = [obs] + [(obs + mixing_stats(g, z ^ x)["D"]) / 2 for x in np.eye(g.n, dtype=np.int8)]
    greedy = _greedy_patient_pooled_primal(*pair, **opts, B_s_p=None, B_tot_p=1)
    assert min(feasible) - 1e-9 <= greedy[0] <= greedy[1] <= max(feasible) + 1e-9
    active = solve_patient_pooled_bounds(*pair, **opts, B_tot_p=1, mip_rel_gap=1e-9)
    np.testing.assert_allclose([active[k] for k in BOUND_KEYS], [min(feasible)] * 2 + [max(feasible)] * 2,
                               rtol=0, atol=1e-8)
    l_lp2, u_lp2 = lp_pooled_edge_cut_bounds(*pair, **opts, B_s_p=None, B_tot_p=1)
    assert l_lp2 <= min(feasible) + 1e-8 and u_lp2 >= max(feasible) - 1e-8
    print(f"PASS pooled B_tot_p=None/0/1/2 + LP: Orion/{g.field} n={g.n} l_min_exact={free['L_dual']:.2f}", flush=True)


def _check_paired_predictions(fields, extras, factors) -> None:
    max_diag_error = 0.0
    iid, spatial = generate_paired_synthetic_scores(fields, factors, 0.98, 0)
    mu = float(norm.ppf(0.98))
    for g in fields:
        key = (g.study, g.field)
        signal = mu * (2.0 * g.y_true - 1.0)
        z = np.random.default_rng(seed(("m3_paired_base", 0, g.study, g.field))).standard_normal(g.n)
        L = factors[key]
        assert np.array_equal(iid[key], signal + z)
        assert np.array_equal(spatial[key], signal + L @ z)
        # Var((Lz)_i) is the squared row norm, not the empirical variance of a single realization.
        diag_error = float(np.max(np.abs(np.einsum("ij,ij->i", L, L) - 1.0)))
        assert diag_error < 1e-12, (key, diag_error)
        max_diag_error = max(max_diag_error, diag_error)

    rows = []
    for arm, scores in (("iid", iid), ("spatial_corr", spatial)):
        # Exercise the same out-of-sample threshold and cohort denominators without synthetic MILPs.
        arm_rows = []
        for fi, (tr, _, test) in enumerate(_locked_splits(fields, "All_112pts", False)):
            pred = fit_nonoracle_predictor([g for g in fields if g.patient in tr],
                                          lambda g: scores[(g.study, g.field)], "youden_raw")
            by_pt = {}
            for g in fields:
                if g.patient in test:
                    by_pt.setdefault(g.patient, []).append(g)
            for pt_f in by_pt.values():
                meta, _ = _patient_metadata(pt_f, [pred(g)[1] for g in pt_f], extras)
                arm_rows.append({
                    **meta, "study": "All_112pts", "model": f"sim_98_{arm}", "error_structure": arm,
                    "fold": fi, "draw_id": 0, "rule": "youden_raw", "budget_mode": "prediction_only",
                })
        df = pd.DataFrame(arm_rows)
        assert len(df) == df["patient"].nunique() == 112 and df["n_cells"].sum() == 43860
        accs = {st: _cell_metrics(df[df["cohort"] == st])["cell_acc"] for st in STUDIES}
        assert len(set(accs.values())) == len(STUDIES)
        print(f"98% draw 0 {arm} cell_acc " + " ".join(f"{st}={v:.6f}" for st, v in accs.items()))
        rows.extend(arm_rows)
    verify_split_invariance(rows)
    print(f"PASS paired: shared z_base, max|diag - 1|={max_diag_error:.3e}, identical folds and D_true for 112 patients")


def run_self_check(fields, extras, cholesky_map, pool, time_limit: float = 1.0) -> None:
    """Verify exact status/pooling, Orion actual_T across all 5 modes, and paired invariants (no files written)."""
    orion = [g for g in fields if g.study == "Orion"]
    _check_status_and_pooling(orion)
    summaries, patients = [], []
    limit = float(time_limit)
    for mode in BUDGET_MODES:
        t0 = time.perf_counter()
        sr, pr = run_config(
            orion, extras, lambda g: extras[(g.study, g.field)]["actual_T_log"],
            "Orion", "actual_T", "youden_raw", mode, pool=pool, time_limit=limit,
            run_cov_splits=25, include_l2=True,
        )
        print(f"[SELF-CHECK] Orion actual_T {mode:20s} done in {time.perf_counter() - t0:.2f}s", flush=True)
        summaries.extend(sr)
        patients.extend(pr)

    verify_split_invariance(patients)
    assert len(summaries) == 18 and len(patients) == 21 * len(summaries)
    assert len({r["cell_acc"] for r in summaries}) == 1
    groups = {}
    for r in patients:
        bounds = [r[k] for k in BOUND_KEYS]
        assert np.isfinite(bounds).all() and (np.diff(bounds) >= -1e-8).all()
        assert r["status_fine"] == classify_status_fine(*bounds)
        assert not r["true_in_set"] or (r["true_in_interval"] and not r["false_cert"])
        groups.setdefault((r["budget_mode"], r["patient"]), {})[r["tier"]] = r
    for (mode, pid), group in groups.items():
        assert set(group) == set(_tiers(mode, True))
        for parent, child in (("L0_joint", "L0_solo"), ("L0_joint", "L1_joint"), ("L1_joint", "L2_joint")):
            if child in group:
                p, c = group[parent], group[child]
                for lower, upper in (("L_dual", "U_dual"), ("L_primal", "U_primal")):
                    assert p[lower] <= c[lower] + 1e-7 and c[upper] <= p[upper] + 1e-7, (mode, pid, child)
    print(f"Orion actual_T youden_raw: 21 patients, {len(orion)} fields, cell_acc={summaries[0]['cell_acc']:.6f}, "
          f"sign check, pass1={limit:g}s/direction, coverage splits=0")
    print("budget_mode          tier     cert/n  C         W_dual    W_primal  false  undecided")
    zero_cert = 0
    for r in summaries:
        n_cert = r["cert_mixed_pt"] + r["cert_seg_pt"]
        assert (n_cert + r["strict_opposite_ni_pt"] + r["zero_touch_one_sided_pt"]
                + r["pinned_zero_pt"] + r["undecided_pt"]) == r["n_patients"] == 21
        assert np.isfinite(r["cov_set_pt"]) and np.isfinite(r["cov_interval_pt"])
        if n_cert == 0:
            zero_cert += 1
            assert np.isnan(r["false_cert_rate_cond"]) and np.isnan(r["false_cert_rate_given_cert_pt"])
        print(f"{r['budget_mode']:20s} {r['tier']:8s} {n_cert:2d}/{r['n_patients']}  "
              f"{r['cert_rate_pt']:.6f}  {r['mean_width_pt']:.6f}  {r['mean_primal_width_pt']:.6f}  "
              f"{r['false_cert_count_pt']:5d}  {r['undecided_pt']:9d}")
    assert zero_cert > 0
    print(f"PASS 5 modes: identical folds/D_obs/D_true, 6-way counts, soundness violations=0, nesting violations=0, "
          f"conditional rates NaN for {zero_cert} zero-cert rows", flush=True)
    _check_paired_predictions(fields, extras, cholesky_map)


def _check_smoke_tier(rows: list[dict[str, Any]]) -> None:
    for arm in ("iid", "spatial_corr"):
        arm_rows = [r for r in rows if r["error_structure"] == arm]
        accs = {r["study"]: r["cell_acc"] for r in arm_rows}
        assert set(accs) == {"All_112pts", *STUDIES}
        assert all(r["cell_acc"] == accs[r["study"]] for r in arm_rows)
        assert len(set(accs.values())) == len(STUDIES) + 1
        print(f"98% draw 0 {arm} cell_acc " + " ".join(f"{st}={v:.6f}" for st, v in accs.items()))
    draws = _paired_draw_rows([r for r in rows if r["study"] == "All_112pts"], n_draws=1)
    summary = _paired_summary_rows(draws)
    assert len(draws) == len(summary)
    for d, s in zip(draws, summary):
        assert d["tier"] == s["tier"] and s["n_draws"] == 1
        for name in ("delta_C", "delta_W_dual", "delta_W_primal"):
            assert d[name] == s[f"{name}_mean"]


def main() -> None:
    parser = argparse.ArgumentParser(description="M3. conformal certification and paired draws.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--time-limit", type=float, default=0.8, help="Headline Pass-1 seconds per direction.")
    parser.add_argument("--secondary-time-limit", type=float, default=0.4)
    parser.add_argument("--paired-time-limit", type=float, default=0.4)
    parser.add_argument("--tight-n-max", type=int, default=9999)
    parser.add_argument("--pooled-n-max", type=int, default=999999)
    parser.add_argument("--secondary-lp-ni-n", type=int, default=45, help="Use sound LP dual on already-NI secondary windows with n > this.")
    parser.add_argument("--secondary-lp-ni-pooled-n", type=int, default=180, help="Use sound LP dual on already-NI secondary pooled patients with sum_n > this.")
    parser.add_argument("--paired-lp-ni-n", type=int, default=0, help="Use sound LP dual on already-NI paired windows with n > this.")
    parser.add_argument("--paired-lp-ni-pooled-n", type=int, default=0, help="Use sound LP dual on already-NI paired pooled patients with sum_n > this.")
    parser.add_argument("--paired-lp-ni-mode", choices=("knapsack", "edge"), default="knapsack", help="Sound LP relaxation for already-NI paired window graphs.")
    parser.add_argument("--paired-pooled-lp-mode", choices=("knapsack", "edge"), default="edge", help="Sound LP relaxation for already-NI paired pooled patients.")
    parser.add_argument("--paired-draws", type=int, default=30)
    parser.add_argument("--paired-modes", type=str, default=",".join(BUDGET_MODES),
                        help="Comma-separated subset of budget modes for paired draws and timing.")
    parser.add_argument("--paired-include-l2", action="store_true", help="Include the window L2 sensitivity tier in paired runs.")
    parser.add_argument("--only", choices=("all", "real", "tiers", "paired"), default="all")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--self-check", action="store_true", help="Check Orion and paired predictions without writing files.")
    checks.add_argument("--bench-one-draw", action="store_true", help="Time draw 0 at 95%% and 98%% without writing files.")
    checks.add_argument("--smoke-tier", action="store_true", help="Check draw 0 of the 98%% tier without writing files.")
    args = parser.parse_args()
    if args.workers < 1 or args.paired_draws < 1:
        parser.error("--workers and --paired-draws must be positive")
    if any(not np.isfinite(t) or t <= 0 for t in (args.time_limit, args.secondary_time_limit, args.paired_time_limit)):
        parser.error("time limits must be finite and positive")
    modes = [m.strip() for m in args.paired_modes.split(",")]
    if len(set(modes)) != len(modes) or any(m not in BUDGET_MODES for m in modes):
        parser.error("--paired-modes must be a nonempty, duplicate-free subset of " + ",".join(BUDGET_MODES))
    args.paired_modes = ",".join(modes)

    start = time.perf_counter()
    preview = args.self_check or args.bench_one_draw or args.smoke_tier
    real = args.only in ("all", "real") and not preview
    fields, extras = prepare_fields(verify_against_r38=True, load_shift=real)
    cholesky_map = precompute_cholesky(fields) if preview or args.only != "real" else None
    worker_fields = [g for g in fields if g.study == "Orion"] if args.self_check else fields
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(worker_fields,)) as pool:
        if args.self_check:
            run_self_check(fields, extras, cholesky_map, pool, time_limit=args.time_limit)
            print(f"SELF-CHECK PASS ({time.perf_counter() - start:.2f}s, workers={args.workers}, no files written)")
            return
        if args.bench_one_draw:
            bench_start = time.perf_counter()
            for acc in (0.95, 0.98):
                _run_paired_draw(fields, extras, cholesky_map, pool, args, acc, 0, bench=True)
            elapsed = time.perf_counter() - bench_start
            print(f"[BENCH] 95% + 98% draw 0={elapsed:.6f}s, projected 30 draws={30 * elapsed:.2f}s "
                  f"({30 * elapsed / 3600:.2f} h), no files written")
            return
        if args.smoke_tier:
            scores = generate_paired_synthetic_scores(fields, cholesky_map, 0.98, draw_id=0)
            rows = _synthetic_draw(
                fields, extras, scores, pool, args, 0.98, 0,
                ("total_error_window", "size_aware", "total_error_pooled"),
                time_limit=args.time_limit, run_cov_splits=25, include_l2=True, by_cohort=True,
            )
            _check_smoke_tier(rows)
            for r in rows:
                if r["study"] == "All_112pts" and r["tier"] == "L1_joint":
                    _print_result([r], f"[SMOKE] {r['model']} {r['budget_mode']}")
            return

        RESULTS.mkdir(parents=True, exist_ok=True)
        if real:
            run_real_suite(fields, extras, pool, args)
        if args.only in ("all", "tiers"):
            run_tiers_suite(fields, extras, cholesky_map, pool, args)
        if args.only in ("all", "paired"):
            run_paired_delta_suite(fields, extras, cholesky_map, pool, args)
    print(f"M3 finished in {time.perf_counter() - start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()

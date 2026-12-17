"""Module M2: Full 686-field partial-identification audit, homophily position, radii, and patient scaling.

Runs across all 686 fields (112 patients, 43,860 cells, 243,998 edges) in Orion, Schurch, and Haist for:
  - vm_CD3 (primary virtual stain)
  - projected_T (HistoPlexer CNN virtual stain)
  - actual_T (measured protein positive control)
  - morph_center (H&E morphology control)
  - y_true (ground-truth label graph baseline for sign-certification radii)

Outputs in results/:
  - m1_radius.csv.gz
  - m1_phase_transition.csv
  - m2_field_bounds.csv.gz
  - m2_audit_summary.csv
  - m2_patient_scaling.csv
"""
from __future__ import annotations

import sys

# Allow direct execution from an unpacked source tree.
if not __package__:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from certify_then_recover.identification import (
    FieldGraph,
    STATUS_MIXED,
    STATUS_NON_ID,
    STATUS_SEGREGATED,
    STATUS_UNDECIDED,
    load_fields,
    mixing_stats,
    ranked_labels,
    solve_bounds,
    solve_radius,
)
from certify_then_recover.stats_utils import (
    R38_RESULTS,
    RESULTS,
    STUDIES,
    ci,
    flip,
    holm,
    patient_aggregate,
    patient_weights,
    sign_test,
)

AUDIT_MODELS = ("vm_CD3", "projected_T", "actual_T", "morph_center")
RADIUS_SOURCES = ("vm_CD3", "projected_T", "actual_T", "morph_center", "y_true")
ACC_GRID = (0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)


def _conditional_perm_H(graph: FieldGraph, y_true: np.ndarray, y_hat: np.ndarray) -> float:
    """Exact expected H under within-true-class permutation preserving exact (FP, FN)."""
    g = y_true.astype(np.int8)
    z = y_hat.astype(np.int8)
    n0 = int((g == 0).sum())
    n1 = int((g == 1).sum())
    k0 = int(z[g == 0].sum())
    k1 = int(z[g == 1].sum())
    p0 = k0 / n0
    p1 = k1 / n1
    u, v = g[graph.edges_u], g[graph.edges_v]
    cross = np.empty(graph.m, dtype=float)
    same0 = (u == 0) & (v == 0)
    same1 = (u == 1) & (v == 1)
    diff = u != v
    cross[same0] = (2.0 * k0 * (n0 - k0) / (n0 * (n0 - 1))) if n0 > 1 else 0.0
    cross[same1] = (2.0 * k1 * (n1 - k1) / (n1 * (n1 - 1))) if n1 > 1 else 0.0
    cross[diff] = p0 + p1 - 2.0 * p0 * p1
    return float(cross.mean())


def _process_one_field_bounds(args: tuple[FieldGraph, dict[str, tuple[float, float, float, int]]]) -> list[dict[str, Any]]:
    """Worker: compute exact forward and inverse bounds for all AUDIT_MODELS on one field."""
    g, r38_ref = args
    y_true = g.y_true
    k_true = int(y_true.sum())
    st_true = mixing_stats(g, y_true)
    d_true = float(st_true["D"])
    h_true = float(st_true["H"])
    h_mix_true = float(st_true["H_mix"])
    sig_true = float(st_true["sigma_mix"])
    z_true = float(st_true["Z"])

    rows: list[dict[str, Any]] = []
    for model in AUDIT_MODELS:
        y_hat = ranked_labels(g.scores[model], k_true, g.ties)
        st_hat = mixing_stats(g, y_hat)
        d_pred = float(st_hat["D"])
        h_pred = float(st_hat["H"])
        z_pred = float(st_hat["Z"])
        h_cond = _conditional_perm_H(g, y_true, y_hat)
        fp = int(((y_hat == 1) & (y_true == 0)).sum())
        fn = int(((y_hat == 0) & (y_true == 1)).sum())
        assert fp == fn, f"Top-k ranking must give fp==fn, got {fp} vs {fn}"
        wrong = fp + fn
        acc = 1.0 - wrong / g.n

        # Cross-verify against R38 adjacency table
        if model in r38_ref:
            ref_meas, ref_pred, ref_cond, ref_wrong = r38_ref[model]
            assert abs(h_true - ref_meas) < 1e-11, f"meas mismatch {g.field} {model}"
            assert abs(h_pred - ref_pred) < 1e-11, f"pred mismatch {g.field} {model}"
            assert abs(h_cond - ref_cond) < 1e-11, f"cond mismatch {g.field} {model}"
            assert wrong == ref_wrong, f"wrong mismatch {g.field} {model}"

        # 1. Forward-Audit exact (FP, FN) bounds (starting from y_true)
        # Adaptive budget: 0.8s fast exact pass (escalates to 15s if sign status is still undecided!)
        fwd = solve_bounds(
            g, y_true, mode="forward", b_fp=fp, b_fn=fn, exact_counts=True,
            need_tight_bounds=True, time_limit=0.8, mip_rel_gap=1e-3,
        )
        if fwd.status == STATUS_UNDECIDED:
            fwd = solve_bounds(
                g, y_true, mode="forward", b_fp=fp, b_fn=fn, exact_counts=True,
                need_tight_bounds=True, time_limit=15.0, mip_rel_gap=1e-5,
            )
        assert not fwd.infeasible, f"Forward infeasible {g.field} {model}"
        assert fwd.L_dual - 1e-8 <= d_pred <= fwd.U_dual + 1e-8, (
            f"Forward soundness failed {g.field} {model}: d_pred={d_pred} outside [{fwd.L_dual}, {fwd.U_dual}]"
        )

        # Forward homophily position Q_w = (H_pred - H_min) / (H_max - H_min)
        span_primal = fwd.H_max_primal - fwd.H_min_primal
        span_dual = fwd.H_max_dual - fwd.H_min_dual
        if span_primal > 1e-12:
            q_obs = float(np.clip((h_pred - fwd.H_min_primal) / span_primal, 0.0, 1.0))
            q_perm = float(np.clip((h_cond - fwd.H_min_primal) / span_primal, 0.0, 1.0))
            q_diff = q_obs - q_perm
        else:
            q_obs = q_perm = q_diff = np.nan

        # 2. Inverse-Deployment exact-oracle (FP, FN) bounds (starting from y_hat)
        inv = solve_bounds(
            g, y_hat, mode="inverse", b_fp=fp, b_fn=fn, exact_counts=True,
            need_tight_bounds=True, time_limit=0.8, mip_rel_gap=1e-3,
        )
        if inv.status == STATUS_UNDECIDED:
            inv = solve_bounds(
                g, y_hat, mode="inverse", b_fp=fp, b_fn=fn, exact_counts=True,
                need_tight_bounds=True, time_limit=15.0, mip_rel_gap=1e-5,
            )
        assert not inv.infeasible, f"Inverse infeasible {g.field} {model}"
        assert inv.L_dual - 1e-8 <= d_true <= inv.U_dual + 1e-8, (
            f"Inverse soundness failed {g.field} {model}: d_true={d_true} outside [{inv.L_dual}, {inv.U_dual}]"
        )

        # Substantive opposite-sign checks (both >= 5 pp from H_mix, and both |Z| >= 2)
        tol = 1e-9
        fwd_sub05 = bool(fwd.L_primal <= -0.05 + tol and fwd.U_primal >= 0.05 - tol)
        inv_sub05 = bool(inv.L_primal <= -0.05 + tol and inv.U_primal >= 0.05 - tol)
        if sig_true > 1e-12:
            fwd_z_min = fwd.L_primal / sig_true
            fwd_z_max = fwd.U_primal / sig_true
            inv_z_min = inv.L_primal / sig_true
            inv_z_max = inv.U_primal / sig_true
            fwd_z2 = bool(fwd_z_min <= -2.0 + tol and fwd_z_max >= 2.0 - tol)
            inv_z2 = bool(inv_z_min <= -2.0 + tol and inv_z_max >= 2.0 - tol)
        else:
            fwd_z_min = fwd_z_max = inv_z_min = inv_z_max = 0.0
            fwd_z2 = inv_z2 = False

        rows.append(
            {
                "study": g.study,
                "patient": g.patient,
                "core": g.core,
                "field": g.field,
                "site": g.site,
                "fine": g.fine,
                "model": model,
                "n": g.n,
                "k": k_true,
                "m": g.m,
                "fp": fp,
                "fn": fn,
                "wrong": wrong,
                "accuracy": acc,
                "H_true": h_true,
                "H_pred": h_pred,
                "H_cond": h_cond,
                "H_mix": h_mix_true,
                "sigma_mix": sig_true,
                "D_true": d_true,
                "D_pred": d_pred,
                "Z_true": z_true,
                "Z_pred": z_pred,
                "excess_pred_minus_cond": h_pred - h_cond,
                # Forward-Audit bounds & homophily position
                "fwd_L_dual": fwd.L_dual,
                "fwd_L_primal": fwd.L_primal,
                "fwd_U_primal": fwd.U_primal,
                "fwd_U_dual": fwd.U_dual,
                "fwd_width_dual": fwd.U_dual - fwd.L_dual,
                "fwd_width_primal": fwd.U_primal - fwd.L_primal,
                "fwd_H_min_dual": fwd.H_min_dual,
                "fwd_H_min_primal": fwd.H_min_primal,
                "fwd_H_max_primal": fwd.H_max_primal,
                "fwd_H_max_dual": fwd.H_max_dual,
                "fwd_status": fwd.status,
                "fwd_non_id": int(fwd.status == STATUS_NON_ID),
                "fwd_sub05": int(fwd_sub05),
                "fwd_z2": int(fwd_z2),
                "fwd_milp_min": fwd.milp_status_min,
                "fwd_milp_max": fwd.milp_status_max,
                "fwd_runtime": fwd.runtime_sec,
                "Q_obs": q_obs,
                "Q_perm": q_perm,
                "Q_diff": q_diff,
                "Q_span_gap": span_dual - span_primal,
                # Inverse-Deployment bounds
                "inv_L_dual": inv.L_dual,
                "inv_L_primal": inv.L_primal,
                "inv_U_primal": inv.U_primal,
                "inv_U_dual": inv.U_dual,
                "inv_width_dual": inv.U_dual - inv.L_dual,
                "inv_width_primal": inv.U_primal - inv.L_primal,
                "inv_status": inv.status,
                "inv_non_id": int(inv.status == STATUS_NON_ID),
                "inv_sub05": int(inv_sub05),
                "inv_z2": int(inv_z2),
                "inv_z_min": inv_z_min,
                "inv_z_max": inv_z_max,
                "inv_milp_min": inv.milp_status_min,
                "inv_milp_max": inv.milp_status_max,
                "inv_runtime": inv.runtime_sec,
                # Directional flips
                "true_mixed": int(d_true > tol),
                "true_seg": int(d_true < -tol),
                "pred_mixed": int(d_pred > tol),
                "pred_seg": int(d_pred < -tol),
                "flip_mixed_to_seg": int(d_true > tol and d_pred < -tol),
                "flip_seg_to_mixed": int(d_true < -tol and d_pred > tol),
                "flip_mixed_to_seg_05": int(d_true > 0.05 and d_pred < -0.05),
                "flip_seg_to_mixed_05": int(d_true < -0.05 and d_pred > 0.05),
                "flip_mixed_to_seg_z2": int(z_true > 2.0 and z_pred < -2.0),
                "flip_seg_to_mixed_z2": int(z_true < -2.0 and z_pred > 2.0),
            }
        )
    return rows


def _process_one_field_radii(g: FieldGraph) -> list[dict[str, Any]]:
    """Worker: compute exact sign-certification radii r_*(0), r_*^band(0.05), r_*^opp(0.05), r_*^Z(2.0)."""
    k_true = int(g.y_true.sum())
    rows: list[dict[str, Any]] = []
    for src in RADIUS_SOURCES:
        if src == "y_true":
            z = g.y_true
        else:
            z = ranked_labels(g.scores[src], k_true, g.ties)
        st = mixing_stats(g, z)
        r0 = solve_radius(g, z, target_mode="zero", max_bnb_depth=6, max_bnb_nodes=60000, milp_time_limit=4.0)
        if not r0.certified_exact:
            r0 = solve_radius(g, z, target_mode="zero", max_bnb_depth=7, max_bnb_nodes=250000, milp_time_limit=15.0)
        rb = solve_radius(g, z, target_mode="band", delta=0.05, max_bnb_depth=6, max_bnb_nodes=60000, milp_time_limit=4.0)
        if not rb.certified_exact:
            rb = solve_radius(g, z, target_mode="band", delta=0.05, max_bnb_depth=7, max_bnb_nodes=250000, milp_time_limit=15.0)
        rz = solve_radius(g, z, target_mode="z_band", tau=2.0, max_bnb_depth=6, max_bnb_nodes=60000, milp_time_limit=4.0)
        if not rz.certified_exact:
            rz = solve_radius(g, z, target_mode="z_band", tau=2.0, max_bnb_depth=7, max_bnb_nodes=250000, milp_time_limit=15.0)
        if src in ("vm_CD3", "y_true"):
            ro = solve_radius(g, z, target_mode="opposite", delta=0.05, max_bnb_depth=4, max_bnb_nodes=8000, milp_time_limit=0.8)
            ro_rad = ro.radius if ro.radius is not None else -1
            ro_lb = int(ro.radius_lb)
            ro_ex = int(ro.certified_exact)
            ro_meth = ro.method
            ro_dt = ro.runtime_sec
        else:
            ro_rad, ro_lb, ro_ex, ro_meth, ro_dt = -2, -2, 0, "skipped", 0.0
        rows.append(
            {
                "study": g.study,
                "patient": g.patient,
                "core": g.core,
                "field": g.field,
                "source": src,
                "n": g.n,
                "k": k_true,
                "m": g.m,
                "H": float(st["H"]),
                "H_mix": float(st["H_mix"]),
                "D": float(st["D"]),
                "sigma_mix": float(st["sigma_mix"]),
                "Z": float(st["Z"]),
                "abs_D_ge_05": int(abs(float(st["D"])) >= 0.05),
                "abs_Z_ge_2": int(abs(float(st["Z"])) >= 2.0),
                "r_zero": r0.radius if r0.radius is not None else -1,
                "r_zero_lb": int(r0.radius_lb),
                "r_zero_exact": int(r0.certified_exact),
                "r_zero_method": r0.method,
                "r_band05": rb.radius if rb.radius is not None else -1,
                "r_band05_lb": int(rb.radius_lb),
                "r_band05_exact": int(rb.certified_exact),
                "r_band05_method": rb.method,
                "r_opp05": ro_rad,
                "r_opp05_lb": ro_lb,
                "r_opp05_exact": ro_ex,
                "r_opp05_method": ro_meth,
                "r_z2": rz.radius if rz.radius is not None else -1,
                "r_z2_lb": int(rz.radius_lb),
                "r_z2_exact": int(rz.certified_exact),
                "r_z2_method": rz.method,
                "runtime_sec": r0.runtime_sec + rb.runtime_sec + ro_dt + rz.runtime_sec,
            }
        )
    return rows


def build_phase_transition(rad_df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact 686-field phase-transition curves under B = floor(n*(1-a)) for all radii & sources."""
    rows = []
    for src, df_s in rad_df.groupby("source", sort=False):
        for scope_name, sub in [
            ("all_cohorts", df_s),
            ("Orion", df_s[df_s.study == "Orion"]),
            ("Schurch", df_s[df_s.study == "Schurch"]),
            ("Haist", df_s[df_s.study == "Haist"]),
            ("substantive_D05", df_s[df_s.abs_D_ge_05 == 1]),
            ("significant_Z2", df_s[df_s.abs_Z_ge_2 == 1]),
        ]:
            if sub.empty:
                continue
            n_arr = sub["n"].to_numpy(dtype=int)
            for acc in ACC_GRID:
                B = np.floor(n_arr * (1.0 - acc) + 1e-12).astype(int)
                nontriv = B >= 1
                row: dict[str, Any] = {
                    "source": src,
                    "scope": scope_name,
                    "accuracy": acc,
                    "n_fields": int(len(sub)),
                    "n_nontriv_B_ge_1": int(nontriv.sum()),
                    "n_patients": int(sub["patient"].nunique()),
                }
                for col, label in [
                    ("r_zero", "cert_zero"),
                    ("r_band05", "cert_band05"),
                    ("r_opp05", "cert_opp05"),
                    ("r_z2", "cert_z2"),
                ]:
                    rv = sub[col].to_numpy(dtype=int)
                    rlb = sub[f"{col}_lb"].to_numpy(dtype=int)
                    meth = sub[f"{col}_method"].to_numpy(dtype=str)
                    if (rv == -2).all():
                        for suf in (
                            "all_count", "all_rate", "nontriv_count", "nontriv_rate", "pt_rate",
                            "ub_all_count", "ub_all_rate", "ub_nontriv_count", "ub_nontriv_rate", "ub_pt_rate",
                            "all_undecided", "nontriv_undecided",
                        ):
                            row[f"{label}_{suf}"] = np.nan
                        continue
                    # Strictly proved certified: B < r_lb (includes unreachable where r_lb == n + 1 > B)
                    cert_lb = (meth == "unreachable") | (B < rlb)
                    # Upper-bound possible certified: B < r_ub (or True if unreachable / undecided with no witness)
                    cert_ub = (meth == "unreachable") | ((meth == "undecided") & (rv < 0)) | ((rv >= 0) & (B < rv))
                    # Guarantee sound ordering cert_lb <= cert_ub
                    cert_ub = cert_ub | cert_lb
                    undec = cert_ub & (~cert_lb)

                    # Primary columns ALWAYS report strictly proved lower bound (never overstating!)
                    row[f"{label}_all_count"] = int(cert_lb.sum())
                    row[f"{label}_ub_all_count"] = int(cert_ub.sum())
                    row[f"{label}_all_undecided"] = int(undec.sum())
                    row[f"{label}_all_rate"] = float(cert_lb.mean())
                    row[f"{label}_ub_all_rate"] = float(cert_ub.mean())
                    if nontriv.any():
                        row[f"{label}_nontriv_count"] = int(cert_lb[nontriv].sum())
                        row[f"{label}_ub_nontriv_count"] = int(cert_ub[nontriv].sum())
                        row[f"{label}_nontriv_undecided"] = int(undec[nontriv].sum())
                        row[f"{label}_nontriv_rate"] = float(cert_lb[nontriv].mean())
                        row[f"{label}_ub_nontriv_rate"] = float(cert_ub[nontriv].mean())
                    else:
                        row[f"{label}_nontriv_count"] = 0
                        row[f"{label}_ub_nontriv_count"] = 0
                        row[f"{label}_nontriv_undecided"] = 0
                        row[f"{label}_nontriv_rate"] = np.nan
                        row[f"{label}_ub_nontriv_rate"] = np.nan
                    # Patient-equal-weighted rates (core-nested) for both proved LB and possible UB
                    tmp = sub[["study", "patient", "core", "field"]].copy()
                    tmp["lb"] = cert_lb.astype(float)
                    tmp["ub"] = cert_ub.astype(float)
                    pt_agg = patient_aggregate(tmp, ["lb", "ub"], group_cols=("study",))
                    row[f"{label}_pt_rate"] = float(pt_agg["lb"].mean())
                    row[f"{label}_ub_pt_rate"] = float(pt_agg["ub"].mean())
                rows.append(row)
    return pd.DataFrame(rows)


def build_audit_summary(bounds_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize patient-equal weighted non-identifiability, Q_w homophily bias, and directional asymmetry."""
    bounds_df = bounds_df.copy()
    span_dual = bounds_df["fwd_H_max_dual"] - bounds_df["fwd_H_min_dual"]
    ok_d = span_dual > 1e-12
    bounds_df["Q_obs_dual"] = np.where(
        ok_d, np.clip((bounds_df["H_pred"] - bounds_df["fwd_H_min_dual"]) / np.where(ok_d, span_dual, 1.0), 0.0, 1.0), np.nan
    )
    bounds_df["Q_perm_dual"] = np.where(
        ok_d, np.clip((bounds_df["H_cond"] - bounds_df["fwd_H_min_dual"]) / np.where(ok_d, span_dual, 1.0), 0.0, 1.0), np.nan
    )
    bounds_df["Q_diff_dual"] = bounds_df["Q_obs_dual"] - bounds_df["Q_perm_dual"]

    rows = []
    for model, df_m in bounds_df.groupby("model", sort=False):
        for study in list(STUDIES) + ["ALL"]:
            sub = df_m if study == "ALL" else df_m[df_m.study == study]
            pt = patient_aggregate(
                sub,
                [
                    "accuracy",
                    "D_true",
                    "D_pred",
                    "excess_pred_minus_cond",
                    "fwd_non_id",
                    "fwd_sub05",
                    "fwd_z2",
                    "fwd_width_dual",
                    "inv_non_id",
                    "inv_sub05",
                    "inv_z2",
                    "inv_width_dual",
                    "inv_width_primal",
                    "Q_obs",
                    "Q_perm",
                    "Q_diff",
                    "Q_obs_dual",
                    "Q_perm_dual",
                    "Q_diff_dual",
                ],
                group_cols=("study",),
            )
            key = ("m2", model, study)
            row: dict[str, Any] = {
                "model": model,
                "study": study,
                "patients": int(len(pt)),
                "fields": int(len(sub)),
                "fwd_undecided": int((sub.fwd_status == STATUS_UNDECIDED).sum()),
                "inv_undecided": int((sub.inv_status == STATUS_UNDECIDED).sum()),
                "fwd_non_id_fields": int(sub.fwd_non_id.sum()),
                "fwd_non_id_field_rate": float(sub.fwd_non_id.mean()),
                "inv_non_id_fields": int(sub.inv_non_id.sum()),
                "inv_non_id_field_rate": float(sub.inv_non_id.mean()),
                "fwd_sub05_fields": int(sub.fwd_sub05.sum()),
                "inv_sub05_fields": int(sub.inv_sub05.sum()),
                "inv_sub05_field_rate": float(sub.inv_sub05.mean()),
                "inv_z2_fields": int(sub.inv_z2.sum()),
                "inv_z2_field_rate": float(sub.inv_z2.mean()),
                # Directional asymmetry counts across fields
                "true_mixed_fields": int(sub.true_mixed.sum()),
                "true_seg_fields": int(sub.true_seg.sum()),
                "flip_mixed_to_seg": int(sub.flip_mixed_to_seg.sum()),
                "flip_seg_to_mixed": int(sub.flip_seg_to_mixed.sum()),
                "flip_mixed_to_seg_rate": float(sub.flip_mixed_to_seg.sum() / max(1, sub.true_mixed.sum())),
                "flip_seg_to_mixed_rate": float(sub.flip_seg_to_mixed.sum() / max(1, sub.true_seg.sum())),
                "flip_mixed_to_seg_05": int(sub.flip_mixed_to_seg_05.sum()),
                "flip_seg_to_mixed_05": int(sub.flip_seg_to_mixed_05.sum()),
                "flip_mixed_to_seg_z2": int(sub.flip_mixed_to_seg_z2.sum()),
                "flip_seg_to_mixed_z2": int(sub.flip_seg_to_mixed_z2.sum()),
                "max_fwd_gap": float((sub.fwd_width_dual - sub.fwd_width_primal).max()),
                "max_inv_gap": float((sub.inv_width_dual - sub.inv_width_primal).max()),
            }
            for col in [
                "accuracy",
                "fwd_non_id",
                "inv_non_id",
                "inv_sub05",
                "inv_z2",
                "inv_width_dual",
                "Q_obs",
                "Q_perm",
                "Q_diff",
                "Q_obs_dual",
                "Q_perm_dual",
                "Q_diff_dual",
                "excess_pred_minus_cond",
            ]:
                vals = pt[col].dropna().to_numpy(dtype=float)
                m_val, lo, hi = ci(vals, (key, col), nboot=20000)
                row[f"{col}_pt"] = m_val
                row[f"{col}_lo"] = lo
                row[f"{col}_hi"] = hi

            # Patient-level hypothesis test on Q_diff = Q_obs - Q_perm (primal and dual span)
            q_vals = pt["Q_diff"].dropna().to_numpy(dtype=float)
            row["Q_diff_n_pt"] = int(len(q_vals))
            row["Q_diff_p_flip"] = flip(q_vals, (key, "Q_diff_flip"))
            st_q = sign_test(q_vals)
            row["Q_diff_neg_pt"] = st_q["negative"]
            row["Q_diff_pos_pt"] = st_q["positive"]
            row["Q_diff_p_sign"] = st_q["p_sign"]
            qd_vals = pt["Q_diff_dual"].dropna().to_numpy(dtype=float)
            row["Q_diff_dual_p_flip"] = flip(qd_vals, (key, "Q_diff_dual_flip"))
            rows.append(row)

    out = pd.DataFrame(rows)
    # Apply NaN-safe Holm across the 3 individual cohorts for each model
    out["Q_diff_p_holm"] = np.nan
    out["Q_diff_dual_p_holm"] = np.nan
    for model in AUDIT_MODELS:
        mask = (out["model"] == model) & (out["study"].isin(STUDIES))
        out.loc[mask, "Q_diff_p_holm"] = holm(out.loc[mask, "Q_diff_p_flip"].to_numpy())
        out.loc[mask, "Q_diff_dual_p_holm"] = holm(out.loc[mask, "Q_diff_dual_p_flip"].to_numpy())
    return out


def build_patient_scaling(bounds_df: pd.DataFrame) -> pd.DataFrame:
    """Empirical verification of Patient-Level Aggregation Theorem: W_p = sum a_{pw} W_w vs 1/sqrt(F_p)."""
    rows = []
    for model, df_m in bounds_df.groupby("model", sort=False):
        for weight_scheme, core_col in [("core_nested", "core"), ("field_equal", None)]:
            d = df_m.copy()
            d["a_pw"] = patient_weights(d, patient_col="patient", core_col=core_col)
            for (study, patient), g in d.groupby(["study", "patient"], sort=True):
                a = g["a_pw"].to_numpy(dtype=float)
                assert abs(a.sum() - 1.0) < 1e-11
                f_p = int(len(g))
                n_eff = float(1.0 / np.sum(a * a))
                d_true_p = float(np.dot(a, g["D_true"]))
                d_pred_p = float(np.dot(a, g["D_pred"]))
                l_dual_p = float(np.dot(a, g["inv_L_dual"]))
                l_prim_p = float(np.dot(a, g["inv_L_primal"]))
                u_prim_p = float(np.dot(a, g["inv_U_primal"]))
                u_dual_p = float(np.dot(a, g["inv_U_dual"]))
                w_p_dual = u_dual_p - l_dual_p
                w_p_prim = u_prim_p - l_prim_p
                # Direct sum of field widths (verify theorem identity W_p == sum a_{pw} W_w)
                w_sum_check = float(np.dot(a, g["inv_width_dual"]))
                assert abs(w_p_dual - w_sum_check) < 1e-11
                # Compare against hypothetical i.i.d. random-error scaling sqrt(sum a_{pw}^2 W_w^2)
                w_iid_hyp = float(np.sqrt(np.sum((a * g["inv_width_dual"].to_numpy(dtype=float)) ** 2)))
                sig_p = float(np.sqrt(np.sum((a * g["sigma_mix"].to_numpy(dtype=float)) ** 2)))
                assert l_dual_p - 1e-8 <= d_true_p <= u_dual_p + 1e-8, f"Patient bound unsound {study} {patient} {model}"
                pt_status = (
                    STATUS_MIXED if l_dual_p > 1e-9
                    else STATUS_SEGREGATED if u_dual_p < -1e-9
                    else STATUS_NON_ID if (l_prim_p <= 1e-9 and u_prim_p >= -1e-9)
                    else STATUS_UNDECIDED
                )
                rows.append(
                    {
                        "model": model,
                        "weight_scheme": weight_scheme,
                        "study": study,
                        "patient": patient,
                        "n_fields": f_p,
                        "n_cores": int(g["core"].nunique()),
                        "n_eff_fields": n_eff,
                        "D_true_p": d_true_p,
                        "D_pred_p": d_pred_p,
                        "L_dual_p": l_dual_p,
                        "L_primal_p": l_prim_p,
                        "U_primal_p": u_prim_p,
                        "U_dual_p": u_dual_p,
                        "W_p_dual": w_p_dual,
                        "W_p_primal": w_p_prim,
                        "W_p_iid_hypothetical": w_iid_hyp,
                        "inflation_vs_iid": (w_p_dual / w_iid_hyp) if w_iid_hyp > 1e-12 else 1.0,
                        "sigma_mix_p": sig_p,
                        "pt_status": pt_status,
                        "pt_non_id": int(pt_status == STATUS_NON_ID),
                        "pt_sub05": int(l_prim_p <= -0.05 + 1e-9 and u_prim_p >= 0.05 - 1e-9),
                        "mean_field_non_id": float(np.dot(a, g["inv_non_id"])),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    graphs = load_fields(verify_against_r38=True)
    n_workers = min(5, os.cpu_count() or 4)
    print(f"Loaded {len(graphs)} fields; launching M1 radii & M2 bounds across {n_workers} workers...", flush=True)

    # Load R38 adjacency reference lookup for 100% numerical cross-check
    r38_lookup: dict[tuple[str, str], dict[str, tuple[float, float, float, int]]] = {}
    for study in STUDIES:
        adj = pd.read_csv(R38_RESULTS / f"{study}_adjacency.csv.gz")
        for r in adj.itertuples(index=False):
            if r.model in AUDIT_MODELS:
                r38_lookup.setdefault((study, r.field), {})[r.model] = (
                    float(r.measured),
                    float(r.predicted),
                    float(r.conditional),
                    int(r.wrong),
                )

    # 1. Exact sign-certification radii across all 686 fields x 5 sources
    t1 = time.perf_counter()
    rad_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, chunk in enumerate(pool.map(_process_one_field_radii, graphs, chunksize=4), 1):
            rad_rows.extend(chunk)
            if idx % 100 == 0 or idx == len(graphs):
                print(f"  [M1 radii] {idx}/{len(graphs)} fields ({time.perf_counter()-t1:.1f}s)", flush=True)
    rad_df = pd.DataFrame(rad_rows).sort_values(["study", "field", "source"]).reset_index(drop=True)
    rad_df.to_csv(RESULTS / "m1_radius.csv.gz", index=False)
    pt_phase = build_phase_transition(rad_df)
    pt_phase.to_csv(RESULTS / "m1_phase_transition.csv", index=False)
    print(
        f"M1 radii completed in {time.perf_counter()-t1:.2f}s | rows={len(rad_df)} | "
        f"inexact: r0={(rad_df.r_zero_exact==0).sum()}, rb={(rad_df.r_band05_exact==0).sum()}, "
        f"ro(vm+true)={((rad_df.source.isin(['vm_CD3','y_true']))&(rad_df.r_opp05_exact==0)).sum()}, "
        f"rz={(rad_df.r_z2_exact==0).sum()}",
        flush=True,
    )

    # 2. Full 686-field Forward & Inverse Bounds across 4 models
    t2 = time.perf_counter()
    tasks = [(g, r38_lookup[(g.study, g.field)]) for g in graphs]
    bnd_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, chunk in enumerate(pool.map(_process_one_field_bounds, tasks, chunksize=2), 1):
            bnd_rows.extend(chunk)
            if idx % 100 == 0 or idx == len(graphs):
                u_f = sum(r["fwd_status"] == STATUS_UNDECIDED for r in bnd_rows)
                u_i = sum(r["inv_status"] == STATUS_UNDECIDED for r in bnd_rows)
                print(f"  [M2 bounds] {idx}/{len(graphs)} fields ({time.perf_counter()-t2:.1f}s | undec fwd={u_f}, inv={u_i})", flush=True)
    bounds_df = pd.DataFrame(bnd_rows).sort_values(["study", "field", "model"]).reset_index(drop=True)
    bounds_df.to_csv(RESULTS / "m2_field_bounds.csv.gz", index=False)
    print(
        f"M2 bounds completed in {time.perf_counter()-t2:.2f}s | rows={len(bounds_df)} | "
        f"fwd_undecided={(bounds_df.fwd_status==STATUS_UNDECIDED).sum()} | "
        f"inv_undecided={(bounds_df.inv_status==STATUS_UNDECIDED).sum()}",
        flush=True,
    )

    # 3. Audit summary & Patient-level scaling verification
    summary_df = build_audit_summary(bounds_df)
    summary_df.to_csv(RESULTS / "m2_audit_summary.csv", index=False)

    scaling_df = build_patient_scaling(bounds_df)
    scaling_df.to_csv(RESULTS / "m2_patient_scaling.csv", index=False)

    # Print crisp verification summaries
    print("\n=== M2 AUDIT SUMMARY (ALL MODELS, ALL COHORTS + PER-COHORT FOR vm_CD3) ===", flush=True)
    show = summary_df[(summary_df.study == "ALL") | (summary_df.model == "vm_CD3")]
    cols_show = [
        "model", "study", "patients", "fields", "accuracy_pt",
        "fwd_non_id_fields", "inv_non_id_fields", "inv_non_id_pt", "inv_sub05_fields", "inv_z2_fields",
        "Q_obs_pt", "Q_perm_pt", "Q_diff_pt", "Q_diff_p_flip", "Q_diff_p_holm",
        "fwd_undecided", "inv_undecided",
    ]
    print(show[cols_show].round(4).to_string(index=False), flush=True)

    print("\n=== M1 RADIUS SUMMARY (vm_CD3 vs y_true vs actual_T) ===", flush=True)
    for src in ("vm_CD3", "projected_T", "actual_T", "y_true"):
        s = rad_df[rad_df.source == src]
        r0 = s["r_zero"]
        s05 = s[s.abs_D_ge_05 == 1]
        sz2 = s[s.abs_Z_ge_2 == 1]
        print(
            f"  {src:11s}: r0 med={r0.median():.1f} IQR=[{r0.quantile(0.25):.1f},{r0.quantile(0.75):.1f}] "
            f"(r<=1: {(r0<=1).sum()}/686, r<=2: {(r0<=2).sum()}/686) | "
            f"on |D|>=0.05 (n={len(s05)}): r0 med={s05.r_zero.median():.1f}, r_band05 med={s05.r_band05.median():.1f} | "
            f"on |Z|>=2 (n={len(sz2)}): r0 med={sz2.r_zero.median():.1f}, r_z2 med={sz2.r_z2.median():.1f}",
            flush=True,
        )

    print("\n=== M2 PATIENT SCALING (vm_CD3, core_nested) ===", flush=True)
    sc = scaling_df[(scaling_df.model == "vm_CD3") & (scaling_df.weight_scheme == "core_nested")]
    rho_w, p_w = spearmanr(sc["n_fields"], sc["W_p_dual"])
    rho_iid, p_iid = spearmanr(sc["n_fields"], sc["W_p_iid_hypothetical"])
    print(
        f"  Patients={len(sc)} | pt_non_id={sc.pt_non_id.sum()}/{len(sc)} ({sc.pt_non_id.mean()*100:.2f}%) | "
        f"pt_sub05={sc.pt_sub05.sum()}/{len(sc)} ({sc.pt_sub05.mean()*100:.2f}%) | "
        f"Spearman(F_p, W_p)={rho_w:+.3f} (p={p_w:.3g}) vs Spearman(F_p, W_iid)={rho_iid:+.3f} (p={p_iid:.3g})",
        flush=True,
    )
    bins = pd.cut(sc["n_fields"], bins=[0, 1, 3, 7, 100], labels=["1", "2-3", "4-7", "8+"])
    print(
        sc.groupby(bins, observed=True)[["n_fields", "W_p_dual", "W_p_iid_hypothetical", "inflation_vs_iid", "pt_non_id", "pt_sub05"]]
        .mean()
        .round(4)
        .to_string(),
        flush=True,
    )
    print(f"\nTotal M1+M2 wall time: {time.perf_counter()-t_start:.2f}s", flush=True)


def _refresh_one_row(args: tuple[FieldGraph, dict[str, Any]]) -> dict[str, Any]:
    """Re-solve ONLY inexact radius entries on an existing m1_radius row and populate exact radius_lb."""
    g, row = args
    row = dict(row)
    src = str(row["source"])
    k_true = int(g.y_true.sum())
    z = g.y_true if src == "y_true" else ranked_labels(g.scores[src], k_true, g.ties)

    # Default exact lb from existing exact rows
    for col in ("r_zero", "r_band05", "r_opp05", "r_z2"):
        meth = str(row[f"{col}_method"])
        rv = int(row[col])
        if meth == "skipped" or rv == -2:
            row[f"{col}_lb"] = -2
        elif meth == "unreachable":
            row[f"{col}_lb"] = g.n + 1
        elif int(row[f"{col}_exact"]) == 1:
            row[f"{col}_lb"] = rv
        else:
            row[f"{col}_lb"] = 1

    # Re-solve any inexact primary radii (or opposite D==0 trivial_zero)
    if int(row["r_zero_exact"]) == 0:
        r0 = solve_radius(g, z, target_mode="zero", max_bnb_depth=7, max_bnb_nodes=250000, milp_time_limit=15.0)
        row["r_zero"] = r0.radius if r0.radius is not None else -1
        row["r_zero_lb"] = int(r0.radius_lb)
        row["r_zero_exact"] = int(r0.certified_exact)
        row["r_zero_method"] = r0.method

    if int(row["r_band05_exact"]) == 0:
        rb = solve_radius(g, z, target_mode="band", delta=0.05, max_bnb_depth=7, max_bnb_nodes=250000, milp_time_limit=15.0)
        row["r_band05"] = rb.radius if rb.radius is not None else -1
        row["r_band05_lb"] = int(rb.radius_lb)
        row["r_band05_exact"] = int(rb.certified_exact)
        row["r_band05_method"] = rb.method

    if int(row["r_z2_exact"]) == 0:
        rz = solve_radius(g, z, target_mode="z_band", tau=2.0, max_bnb_depth=7, max_bnb_nodes=250000, milp_time_limit=15.0)
        row["r_z2"] = rz.radius if rz.radius is not None else -1
        row["r_z2_lb"] = int(rz.radius_lb)
        row["r_z2_exact"] = int(rz.certified_exact)
        row["r_z2_method"] = rz.method

    if src in ("vm_CD3", "y_true") and (int(row["r_opp05_exact"]) == 0 or abs(float(row["D"])) <= 1e-11):
        ro = solve_radius(g, z, target_mode="opposite", delta=0.05, max_bnb_depth=4, max_bnb_nodes=12000, milp_time_limit=0.6)
        row["r_opp05"] = ro.radius if ro.radius is not None else -1
        row["r_opp05_lb"] = int(ro.radius_lb)
        row["r_opp05_exact"] = int(ro.certified_exact)
        row["r_opp05_method"] = ro.method

    return row


def refresh_radii_and_summaries() -> None:
    """Fast surgical refresh: re-solve inexact m1_radius rows, add radius_lb, rebuild phase transition & M2 summary."""
    t0 = time.perf_counter()
    graphs = load_fields(verify_against_r38=True)
    gmap = {(g.study, g.field): g for g in graphs}
    rad_old = pd.read_csv(RESULTS / "m1_radius.csv.gz")
    rows_in = rad_old.to_dict(orient="records")
    # Identify which rows actually need compute vs instant copy
    need_work = []
    done_rows = []
    for row in rows_in:
        src = str(row["source"])
        needs = (
            int(row["r_zero_exact"]) == 0
            or int(row["r_band05_exact"]) == 0
            or int(row["r_z2_exact"]) == 0
            or (src in ("vm_CD3", "y_true") and (int(row["r_opp05_exact"]) == 0 or abs(float(row["D"])) <= 1e-11))
        )
        g = gmap[(str(row["study"]), str(row["field"]))]
        if needs:
            need_work.append((g, row))
        else:
            done_rows.append(_refresh_one_row((g, row)))

    n_workers = min(5, os.cpu_count() or 4)
    print(f"Refreshing {len(need_work)} inexact rows ({len(done_rows)} already exact) across {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, res_row in enumerate(pool.map(_refresh_one_row, need_work, chunksize=4), 1):
            done_rows.append(res_row)
            if idx % 100 == 0 or idx == len(need_work):
                print(f"  [refresh] {idx}/{len(need_work)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    col_order = [
        "study", "patient", "core", "field", "source", "n", "k", "m",
        "H", "H_mix", "D", "sigma_mix", "Z", "abs_D_ge_05", "abs_Z_ge_2",
        "r_zero", "r_zero_lb", "r_zero_exact", "r_zero_method",
        "r_band05", "r_band05_lb", "r_band05_exact", "r_band05_method",
        "r_opp05", "r_opp05_lb", "r_opp05_exact", "r_opp05_method",
        "r_z2", "r_z2_lb", "r_z2_exact", "r_z2_method", "runtime_sec",
    ]
    rad_new = pd.DataFrame(done_rows)[col_order].sort_values(["study", "field", "source"]).reset_index(drop=True)
    rad_new.to_csv(RESULTS / "m1_radius.csv.gz", index=False)

    pt_phase = build_phase_transition(rad_new)
    pt_phase.to_csv(RESULTS / "m1_phase_transition.csv", index=False)

    bounds_df = pd.read_csv(RESULTS / "m2_field_bounds.csv.gz")
    summary_df = build_audit_summary(bounds_df)
    summary_df.to_csv(RESULTS / "m2_audit_summary.csv", index=False)

    print(
        f"Refresh complete in {time.perf_counter()-t0:.1f}s | remaining inexact: "
        f"r0={(rad_new.r_zero_exact==0).sum()} (vm={(rad_new[rad_new.source=='vm_CD3'].r_zero_exact==0).sum()}), "
        f"rb={(rad_new.r_band05_exact==0).sum()}, rz={(rad_new.r_z2_exact==0).sum()}",
        flush=True,
    )
    vm_pt = pt_phase[(pt_phase.source == "vm_CD3") & (pt_phase.scope == "all_cohorts")]
    print("\n=== UPDATED vm_CD3 PHASE TRANSITION [cert_lb, cert_ub] ===", flush=True)
    print(
        vm_pt[
            [
                "accuracy", "n_nontriv_B_ge_1",
                "cert_zero_nontriv_count", "cert_zero_ub_nontriv_count", "cert_zero_nontriv_undecided",
                "cert_zero_nontriv_rate", "cert_zero_ub_nontriv_rate",
                "cert_band05_nontriv_count", "cert_band05_nontriv_undecided",
                "cert_z2_nontriv_count", "cert_z2_nontriv_undecided",
            ]
        ].round(4).to_string(index=False),
        flush=True,
    )
    print("\n=== UPDATED vm_CD3 DUAL-SPAN Q_w CHECK ===", flush=True)
    vm_s = summary_df[(summary_df.model == "vm_CD3") & (summary_df.study.isin(list(STUDIES) + ["ALL"]))]
    print(vm_s[["study", "Q_diff_pt", "Q_diff_p_holm", "Q_diff_dual_pt", "Q_diff_dual_lo", "Q_diff_dual_hi", "Q_diff_dual_p_holm"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    if "--refresh-radii" in sys.argv:
        refresh_radii_and_summaries()
    else:
        main()

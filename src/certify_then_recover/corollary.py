"""M4. Stability-vs-Certification Corollary & Compact Mechanistic Morphotype Control.

Strictly read-only on round37 and round38 outputs. Writes ONLY:
  - results/m4_stability_corollary.csv
  - results/m4_ensemble_certification.csv
  - results/m4_mechanistic_morphotype.csv
  - results/m4_spatial_error_corr.csv

Reuses Module M1's brute-force-verified 4-stage solver (`identification.py`) and
`stats_utils.py` (NaN-safe Holm, 20k patient bootstrap, exact/MC sign-flip) for
100% cross-module mathematical parity.

Framing boundary (per Phase 2 novelty firewall #17):
  - Part 1 is strictly a corollary/refutation testing whether standard ViT phase
    marginalization / multi-origin averaging (Ercan et al. 2026) can escape the
    partial-identification trap, demonstrating a heterotypic stability paradox
    (variance drops ~56-63% while persistent false-negative omissions on true T-B
    contacts remain locked in and sign non-identifiability persists). Explicitly
    fixes Round 38 `trajectories.py:52` k=0 self-match bug and logs exact deltas.
  - Part 2 provides the compact mechanistic control explaining WHY virtual staining
    errors are spatially correlated and homophilic (small-round-lymphocyte morphotype
    test via Haist equidistant T-B-NK vs myeloid/epithelial triplets, plus edge-level
    within-class signed-error spatial autocorrelation rho_err_signed and vm_CD45
    rank-equivalence across all 686 graphs).
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from certify_then_recover.identification import (
    STATUS_MIXED,
    STATUS_NON_ID,
    STATUS_SEGREGATED,
    STATUS_UNDECIDED,
    FieldGraph,
    build_edges,
    mixing_stats,
    ranked_labels,
    solve_bounds,
    solve_radius,
)
from certify_then_recover.stats_utils import (
    R37_RESULTS,
    R38_RESULTS,
    RESULTS,
    STUDIES,
    ci,
    flip,
    holm,
    patient_aggregate,
    sign_test,
)

EPS = 1e-12


# ---------------------------------------------------------------------------
# Graph, ranking, and conditional-permutation helpers
# ---------------------------------------------------------------------------

def make_field_graph(a0: pd.DataFrame) -> FieldGraph:
    """Build an M1 FieldGraph from a single-field cell dataframe (e.g., vm_dense offset==0)."""
    xy = a0[["xum", "yum"]].to_numpy(dtype=np.float64)
    eu, ev, ed = build_edges(xy)
    n = len(a0)
    m = len(eu)
    assert m > 0, f"Empty graph in {a0['field'].iloc[0]}"
    deg = np.bincount(np.concatenate([eu, ev]), minlength=n).astype(np.int32)
    adj_lists: list[list[int]] = [[] for _ in range(n)]
    inc_lists: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for idx, (u, v) in enumerate(zip(eu, ev)):
        iu, iv = int(u), int(v)
        adj_lists[iu].append(iv)
        adj_lists[iv].append(iu)
        inc_lists[iu].append((iv, idx))
        inc_lists[iv].append((iu, idx))
    adj_arrs = [np.asarray(nb, dtype=np.int32) for nb in adj_lists]
    row0 = a0.iloc[0]
    return FieldGraph(
        study=str(row0["study"]),
        patient=str(row0["patient"]),
        core=str(row0["core"]),
        field=str(row0["field"]),
        site=str(row0["site"]) if "site" in a0.columns else "unknown",
        fine=bool(row0["fine"]),
        phase=bool(row0["phase"]) if "phase" in a0.columns else False,
        n=n,
        m=m,
        edges_u=eu,
        edges_v=ev,
        edge_dist=ed,
        degree=deg,
        adj=adj_arrs,
        inc=inc_lists,
        y_true=a0["labelT"].to_numpy(dtype=np.int8),
        ties=a0["ties"].to_numpy(dtype=np.uint64),
        scores={},
        xy=xy,
        cid=a0["cid"].to_numpy(dtype=np.int64),
    )


def ranked_call(scores: np.ndarray, k: int, ties: np.ndarray) -> np.ndarray:
    """Top-k binary classification as bool array (exact match to M1 ranked_labels)."""
    return ranked_labels(scores, k, ties).astype(bool)


def half_call(scores: np.ndarray, ties: np.ndarray) -> np.ndarray:
    """Oracle-free top-half (floor(n/2)) binary classification as bool array."""
    return ranked_labels(scores, len(scores) // 2, ties).astype(bool)


def conditional_heterotypic(groups: np.ndarray, z: np.ndarray, ei: np.ndarray, ej: np.ndarray) -> np.ndarray:
    """Analytic within-stratum permutation Pr(z_i != z_j)."""
    _, a = np.unique(groups, return_inverse=True)
    n = np.bincount(a)
    k = np.bincount(a, weights=z.astype(float))
    p = k / n
    r, s = a[ei], a[ej]
    cross = p[r] + p[s] - 2.0 * p[r] * p[s]
    same = r == s
    rr = r[same]
    if len(rr):
        cross[same] = 2.0 * k[rr] * (n[rr] - k[rr]) / (n[rr] * (n[rr] - 1))
    return cross


def within_class_reassign(ref: np.ndarray, new: np.ndarray, y: np.ndarray, ties: np.ndarray) -> np.ndarray:
    """Reassign ref scores within each truth class according to new score rank order."""
    src = np.arange(len(y))
    for label in (False, True):
        u = np.where(y == label)[0]
        pick = u[np.lexsort((ties[u], -new[u]))]
        src[pick] = u[np.lexsort((ties[u], -ref[u]))]
    return src


# ---------------------------------------------------------------------------
# Part 1A: Stability Paradox & Persistent Omission (fixing R38 k=0 bug)
# ---------------------------------------------------------------------------

def _matched_group_null(M: np.ndarray, T_idx: np.ndarray, B_idx: np.ndarray, groups: np.ndarray) -> np.ndarray:
    u = np.unique(groups[T_idx])
    v = np.unique(groups[B_idx])
    out = np.empty(len(T_idx), dtype=float)
    for a in u:
        for b in v:
            ok = (groups[T_idx] == a) & (groups[B_idx] == b)
            if ok.any():
                out[ok] = M[groups == a][:, groups == b].mean()
    return out


def _trajectory_field_rates(g: pd.DataFrame, model: str) -> dict:
    """Compute exact field-level trajectory metrics, strictly excluding k=0 self-match for repeatability."""
    g_sorted = g.sort_values(["k", "cid"])
    a = g_sorted[g_sorted["k"] == 0]
    y = a["labelT"].to_numpy(dtype=bool)
    ties = a["ties"].to_numpy(dtype=np.uint64)
    xy = a[["xum", "yum"]].to_numpy(dtype=float)
    n = len(y)
    ks = g_sorted["k"].drop_duplicates().to_numpy()
    assert ks[0] == 0 and len(ks) >= 2
    S = g_sorted[model].to_numpy(dtype=float).reshape(len(ks), n)
    cids = g_sorted["cid"].to_numpy().reshape(len(ks), n)
    assert np.all(cids == cids[0:1, :])

    ei, ej, _ = build_edges(xy)
    real = y[ei] ^ y[ej]
    like = ~real
    k_true = int(y.sum())

    Z = np.stack([ranked_call(s, k_true, ties) for s in S])  # (M, n)
    H = Z[:, ei] ^ Z[:, ej]  # (M, m)

    stable_all = np.all(H == H[0:1, :], axis=0)
    stable_non_origin = np.all(H[1:, :] == H[1:2, :], axis=0)
    origin_correct = H[0] == real

    out: dict = dict(
        study=str(a["study"].iloc[0]),
        patient=str(a["patient"].iloc[0]),
        core=str(a["core"].iloc[0]),
        field=str(a["field"].iloc[0]),
        fine=bool(a["fine"].iloc[0]),
        model=model,
        n_shifts_total=len(ks),
        n_shifts_non_origin=len(ks) - 1,
        edges=len(ei),
        TB_edges=int(real.sum()),
    )

    # Consensus accuracy gaps (evaluated on origin call H[0])
    for name, ok in [
        ("overall", np.ones(len(ei), dtype=bool)),
        ("TB", real),
        ("like", like),
        ("predicted_TB", H[0]),
        ("predicted_like", ~H[0]),
    ]:
        for tag, keep in [("non_origin", stable_non_origin), ("all_shifts", stable_all)]:
            q = ok & keep
            r = ok & ~keep
            out[f"{tag}_{name}_acc_gap"] = (
                float(origin_correct[q].mean() - origin_correct[r].mean())
                if (q.any() and r.any())
                else np.nan
            )

    out["repeatability_non_origin_all_edges"] = float((~(H[1:] ^ H[0:1])).mean())
    out["repeatability_non_origin_like"] = float((~(H[1:, like] ^ H[0:1, like])).mean()) if like.any() else np.nan

    if not real.any():
        return out

    # Explicit R38 trajectories.py:52 k=0 self-match bug fix & exact delta
    rep_with_k0 = float((~(H[:, real] ^ H[0:1, real])).mean())
    rep_non_origin = float((~(H[1:, real] ^ H[0:1, real])).mean())
    out["repeatability_with_k0_bug"] = rep_with_k0
    out["repeatability_non_origin"] = rep_non_origin
    out["repeatability_k0_bug_delta"] = rep_with_k0 - rep_non_origin

    T_idx = np.where(y[ei], ei, ej)[real]
    B_idx = np.where(y[ei], ej, ei)[real]
    assert y[T_idx].all() and not y[B_idx].any()

    # Exact bitmask trajectory equality across ALL shifts (k=0..M-1) and NON-ORIGIN shifts (k=1..M-1)
    M_tot = len(ks)
    bits_all = (np.array([1 << b for b in range(M_tot)], dtype=np.uint64)[:, None] * Z.astype(np.uint64)).sum(axis=0)
    xor_all = bits_all[:, None] ^ bits_all[None, :]
    same_all = xor_all == 0
    diff_all = xor_all == np.uint64((1 << M_tot) - 1)
    assert np.array_equal(same_all[T_idx, B_idx], (~H[:, real]).all(axis=0))
    assert np.array_equal(diff_all[T_idx, B_idx], H[:, real].all(axis=0))

    M_no = M_tot - 1
    bits_no = (np.array([1 << b for b in range(M_no)], dtype=np.uint64)[:, None] * Z[1:].astype(np.uint64)).sum(axis=0)
    xor_no = bits_no[:, None] ^ bits_no[None, :]
    same_no = xor_no == 0
    diff_no = xor_no == np.uint64((1 << M_no) - 1)
    assert np.array_equal(same_no[T_idx, B_idx], (~H[1:, real]).all(axis=0))
    assert np.array_equal(diff_no[T_idx, B_idx], H[1:, real].all(axis=0))

    deg = np.bincount(np.r_[ei, ej], minlength=n)
    quad = (xy[:, 0] >= 0).astype(int) + 2 * (xy[:, 1] >= 0).astype(int)

    for prefix, sm, dm in [("", same_all, diff_all), ("non_origin_", same_no, diff_no)]:
        pm_obs = float(sm[T_idx, B_idx].mean())
        pm_null = float(sm[y][:, ~y].mean())
        ph_obs = float(dm[T_idx, B_idx].mean())
        ph_null = float(dm[y][:, ~y].mean())
        out[f"{prefix}persist_miss"] = pm_obs
        out[f"{prefix}persist_miss_null"] = pm_null
        out[f"{prefix}persist_miss_diff"] = pm_obs - pm_null
        out[f"{prefix}persist_hit"] = ph_obs
        out[f"{prefix}persist_hit_null"] = ph_null
        out[f"{prefix}persist_hit_diff"] = ph_obs - ph_null
        if prefix == "":
            for key, labels in [("start", Z[0].astype(int)), ("quad", quad), ("degree", deg)]:
                out[f"persist_miss_{key}"] = pm_obs - float(
                    _matched_group_null(sm, T_idx, B_idx, 2 * labels + y.astype(int)).mean()
                )
                out[f"persist_hit_{key}"] = ph_obs - float(
                    _matched_group_null(dm, T_idx, B_idx, 2 * labels + y.astype(int)).mean()
                )

    out["raw_miss"] = float(1.0 - H[0, real].mean())
    out["unstable"] = float(1.0 - out["persist_miss"] - out["persist_hit"])
    out["unstable_diff"] = float(-out["persist_miss_diff"] - out["persist_hit_diff"])
    return out


def run_part1a_stability_corollary() -> pd.DataFrame:
    """Recompute phase (210 windows) and cycle (157 disjoint windows) stability paradox fixing k=0 bug."""
    rows: list[dict] = []
    for source in ("phase", "cycle"):
        df = pd.read_csv(R38_RESULTS / f"{source}_readings.csv.gz", float_precision="round_trip")
        for model in ("vm_CD3", "vm_CD45"):
            field_rows = [_trajectory_field_rates(g, model) for _, g in df.groupby("field", sort=False)]
            fdf = pd.DataFrame(field_rows)
            metric_cols = [
                c for c in fdf.columns
                if c not in ("study", "patient", "core", "field", "fine", "model",
                             "n_shifts_total", "n_shifts_non_origin", "edges", "TB_edges")
            ]
            for study in STUDIES:
                sdf = fdf[fdf["study"] == study]
                for subset, sub_df in [("all", sdf), ("fine", sdf[sdf["fine"]])]:
                    if sub_df.empty:
                        continue
                    pt_df = patient_aggregate(sub_df, metric_cols, group_cols=("study",), patient_col="patient", core_col="core")
                    for mcol in metric_cols:
                        vals = pt_df[mcol].dropna().to_numpy(dtype=float)
                        if len(vals) == 0:
                            continue
                        mean_v, lo_v, hi_v = ci(vals, ("m4_stab", source, model, study, subset, mcol))
                        st = sign_test(vals)
                        pf = (
                            flip(vals, ("m4_stab_flip", source, model, study, subset, mcol))
                            if mcol.endswith(("_diff", "_gap", "_delta", "_start", "_quad", "_degree"))
                            else np.nan
                        )
                        rows.append(dict(
                            source=source,
                            model=model,
                            study=study,
                            subset=subset,
                            metric=mcol,
                            patients=len(vals),
                            cores=int(sub_df.loc[sub_df[mcol].notna(), "core"].nunique()),
                            fields=int(sub_df[mcol].notna().sum()),
                            TB_edges=int(sub_df["TB_edges"].sum()),
                            mean=mean_v,
                            lo=lo_v,
                            hi=hi_v,
                            p_flip=pf,
                            p_sign=st["p_sign"],
                            positive=st["positive"],
                            negative=st["negative"],
                        ))

    out_df = pd.DataFrame(rows)
    out_df["p_holm"] = np.nan
    for (_, _, _, _), idx in out_df.groupby(["source", "model", "subset", "metric"]).groups.items():
        pvals = out_df.loc[idx, "p_flip"].to_numpy(dtype=float)
        if np.isfinite(pvals).any():
            out_df.loc[idx, "p_holm"] = holm(pvals)

    out_df.to_csv(RESULTS / "m4_stability_corollary.csv", index=False)
    return out_df


# ---------------------------------------------------------------------------
# Part 1B: Single vs Adjacent-3 vs Dispersed-3 Averaging & M1 Exact Certification
# ---------------------------------------------------------------------------

def _ensemble_field_metrics(g: pd.DataFrame, model: str, threshold_mode: str) -> list[dict]:
    """Evaluate single, adjacent-3 (-1,0,+1), and dispersed-3 (-5,0,+5) on a vm_dense field."""
    g_s = g.sort_values(["offset", "cid"])
    a0 = g_s[g_s["offset"] == 0]
    graph = make_field_graph(a0)
    y = graph.y_true.astype(bool)
    ties = graph.ties
    n = graph.n
    k_true = int(y.sum())
    ei, ej = graph.edges_u, graph.edges_v
    real = y[ei] ^ y[ej]
    like = ~real

    offsets = g_s["offset"].drop_duplicates().to_numpy()
    assert np.array_equal(offsets, np.arange(-14, 15))
    vals = g_s[model].to_numpy(dtype=float).reshape(len(offsets), n)
    cids = g_s["cid"].to_numpy().reshape(len(offsets), n)
    assert np.all(cids == cids[0:1, :])

    shift = 7
    starts = np.arange(5, len(offsets) - 5 - shift)  # 12 disjoint lag-7 pairs
    center_row = 14  # offset == 0

    def call_fn(sc: np.ndarray) -> np.ndarray:
        return ranked_call(sc, k_true, ties) if threshold_mode == "oracle_k" else half_call(sc, ties)

    def pair_order(sc: np.ndarray) -> np.ndarray:
        u = sc[ei[real]] - sc[ej[real]]
        return 0.5 + 0.5 * np.sign(u) * np.where(y[ei[real]], 1.0, -1.0)

    d_true = float(mixing_stats(graph, graph.y_true)["D"])
    base = dict(
        study=graph.study,
        patient=graph.patient,
        core=graph.core,
        field=graph.field,
        fine=graph.fine,
        model=model,
        threshold_mode=threshold_mode,
        cells=n,
        edges=graph.m,
        TB_edges=int(real.sum()),
    )

    out_rows: list[dict] = []
    for m_idx, (method, ix) in enumerate([
        ("single", np.array([0])),
        ("adjacent", np.array([-1, 0, 1])),
        ("spread", np.array([-5, 0, 5])),
    ]):
        # 1. Stability & spatial fidelity across all 12 disjoint lag-7 shift pairs
        rows_p = starts[:, None] + ix[None, :]
        rows_s = rows_p + shift
        pred_p = vals[rows_p].mean(axis=1)
        pred_s = vals[rows_s].mean(axis=1)

        cp = np.stack([call_fn(v) for v in pred_p])
        cs = np.stack([call_fn(v) for v in pred_s])
        ep = cp[:, ei] ^ cp[:, ej]
        es = cs[:, ei] ^ cs[:, ej]
        rp = np.stack([pair_order(v) for v in pred_p]) if real.any() else np.empty((len(starts), 0))
        rs = np.stack([pair_order(v) for v in pred_s]) if real.any() else np.empty((len(starts), 0))

        matched_p = np.stack([conditional_heterotypic(y, z, ei, ej) for z in cp])
        matched_s = np.stack([conditional_heterotypic(y, z, ei, ej) for z in cs])
        e_both = np.vstack([ep, es])
        c_both = np.vstack([cp, cs])
        m_both = np.vstack([matched_p, matched_s])

        if real.any():
            T_idx = np.where(y[ei], ei, ej)[real]
            B_idx = np.where(y[ei], ej, ei)[real]
            pm_pair_list, pm_pair_null_list = [], []
            for t_i in range(len(starts)):
                code2 = cp[t_i].astype(np.int8) + 2 * cs[t_i].astype(np.int8)
                same2 = code2[:, None] == code2[None, :]
                pm_pair_list.append(float(same2[T_idx, B_idx].mean()))
                pm_pair_null_list.append(float(same2[y][:, ~y].mean()))
            persist_TB_miss_pair = float(np.mean(pm_pair_list))
            persist_TB_miss_pair_null = float(np.mean(pm_pair_null_list))
            persist_TB_miss_pair_diff = persist_TB_miss_pair - persist_TB_miss_pair_null

            bits12 = (np.array([1 << b for b in range(len(starts))], dtype=np.uint64)[:, None] * cp.astype(np.uint64)).sum(axis=0)
            same12 = bits12[:, None] == bits12[None, :]
            persist_TB_miss_all12 = float(same12[T_idx, B_idx].mean())
            persist_TB_miss_all12_null = float(same12[y][:, ~y].mean())
            persist_TB_miss_all12_diff = persist_TB_miss_all12 - persist_TB_miss_all12_null

            tb_gaps, like_gaps, ov_gaps = [], [], []
            for t_i in range(len(starts)):
                stab = ep[t_i] == es[t_i]
                corr = ep[t_i] == real
                if (real & stab).any() and (real & ~stab).any():
                    tb_gaps.append(float(corr[real & stab].mean() - corr[real & ~stab].mean()))
                if (like & stab).any() and (like & ~stab).any():
                    like_gaps.append(float(corr[like & stab].mean() - corr[like & ~stab].mean()))
                if stab.any() and (~stab).any():
                    ov_gaps.append(float(corr[stab].mean() - corr[~stab].mean()))
            pair_stable_TB_acc_gap = float(np.mean(tb_gaps)) if tb_gaps else np.nan
            pair_stable_like_acc_gap = float(np.mean(like_gaps)) if like_gaps else np.nan
            pair_stable_overall_acc_gap = float(np.mean(ov_gaps)) if ov_gaps else np.nan
        else:
            persist_TB_miss_pair = persist_TB_miss_pair_null = persist_TB_miss_pair_diff = np.nan
            persist_TB_miss_all12 = persist_TB_miss_all12_null = persist_TB_miss_all12_diff = np.nan
            pair_stable_TB_acc_gap = pair_stable_like_acc_gap = pair_stable_overall_acc_gap = np.nan

        # 2. Central origin (offset=0) exact partial identification & Sign-Certification Radius via M1 solver
        s_center = vals[center_row + ix].mean(axis=0)
        z_center = call_fn(s_center)
        z_i8 = z_center.astype(np.int8)
        fp_c = int((z_center & ~y).sum())
        fn_c = int((~z_center & y).sum())
        n_err_c = fp_c + fn_c

        # Fast exact sign-identifiability via M1 Stage 1->2->4 (exact_counts=True oracle confusion)
        inv = solve_bounds(
            graph,
            z_i8,
            mode="inverse",
            b_fp=fp_c,
            b_fn=fn_c,
            exact_counts=True,
            need_tight_bounds=False,
            time_limit=10.0,
            seed_offset=m_idx,
        )
        assert inv.L_dual - 1e-7 <= d_true <= inv.U_dual + 1e-7, (
            f"Ground truth D={d_true} outside dual bounds [{inv.L_dual}, {inv.U_dual}] on {graph.field}"
        )
        # Substantive >=5 pp opposite-sign feasibility check from constructive primal witnesses
        sub_ni_05 = bool(
            np.isfinite(inv.L_primal)
            and np.isfinite(inv.U_primal)
            and (inv.L_primal <= -0.05 + 1e-9)
            and (inv.U_primal >= 0.05 - 1e-9)
        )

        # Exact Sign-Certification Radius r_*(z; 0) and margin-loss radius r_*^band(z; 0.05) via M1 BnB + MILP
        r0_res = solve_radius(graph, z_i8, target_mode="zero", max_bnb_depth=5, milp_time_limit=8.0)
        r05_res = solve_radius(graph, z_i8, target_mode="band", delta=0.05, max_bnb_depth=5, milp_time_limit=8.0)
        r0 = float(r0_res.radius) if r0_res.radius is not None else np.nan
        r05 = float(r05_res.radius) if r05_res.radius is not None else np.nan

        out_rows.append(dict(
            **base,
            method=method,
            edge_flip=float((ep != es).mean()),
            cell_flip=float((cp != cs).mean()),
            order_flip=float(np.abs(rp - rs).mean()) if rp.size else np.nan,
            single_cell_acc=float((c_both == y[None, :]).mean()),
            balanced_acc=float(0.5 * (c_both[:, y].mean() + 1.0 - c_both[:, ~y].mean())),
            tb_order_auc=float(0.5 * (rp.mean() + rs.mean())) if rp.size else np.nan,
            edge_acc=float((e_both == real[None, :]).mean()),
            edge_TB_recall=float(e_both[:, real].mean()) if real.any() else np.nan,
            edge_TB_fn_rate=float(1.0 - e_both[:, real].mean()) if real.any() else np.nan,
            edge_same_spec=float(1.0 - e_both[:, like].mean()) if like.any() else np.nan,
            heterotypic_deficit=float((e_both - m_both).mean()),
            abs_H_error=float(np.abs(e_both.mean(axis=1) - real.mean()).mean()),
            persist_TB_miss_pair=persist_TB_miss_pair,
            persist_TB_miss_pair_null=persist_TB_miss_pair_null,
            persist_TB_miss_pair_diff=persist_TB_miss_pair_diff,
            persist_TB_miss_all12=persist_TB_miss_all12,
            persist_TB_miss_all12_null=persist_TB_miss_all12_null,
            persist_TB_miss_all12_diff=persist_TB_miss_all12_diff,
            pair_stable_TB_acc_gap=pair_stable_TB_acc_gap,
            pair_stable_like_acc_gap=pair_stable_like_acc_gap,
            pair_stable_overall_acc_gap=pair_stable_overall_acc_gap,
            center_D_true=d_true,
            center_D_obs=float(mixing_stats(graph, z_i8)["D"]),
            center_errors=n_err_c,
            center_error_rate=float(n_err_c) / n,
            oracle_L_dual=float(inv.L_dual),
            oracle_L_primal=float(inv.L_primal),
            oracle_U_primal=float(inv.U_primal),
            oracle_U_dual=float(inv.U_dual),
            oracle_width_primal=float(inv.U_primal - inv.L_primal) if (np.isfinite(inv.L_primal) and np.isfinite(inv.U_primal)) else np.nan,
            oracle_status=inv.status,
            oracle_non_identifiable=float(inv.status == STATUS_NON_ID),
            oracle_certified=float(inv.status in (STATUS_MIXED, STATUS_SEGREGATED)),
            oracle_undecided=float(inv.status == STATUS_UNDECIDED),
            oracle_substantive_ni_05=float(sub_ni_05),
            r_star_zero=r0,
            r_star_frac=r0 / n if np.isfinite(r0) else np.nan,
            r_star_margin05=r05,
            r_star_zero_exact=float(r0_res.certified_exact),
            r_star_margin05_exact=float(r05_res.certified_exact),
            errors_ge_r_star=float(n_err_c >= r0) if np.isfinite(r0) else np.nan,
        ))
    return out_rows


def run_part1b_ensemble_certification() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare single vs adjacent-3 vs dispersed-3 averaging on vm_dense (64 held-out fields)."""
    vd = pd.read_csv(R38_RESULTS / "vm_dense.csv.gz", float_precision="round_trip")
    all_rows: list[dict] = []
    for threshold_mode in ("oracle_k", "non_oracle_half"):
        models = ("vm_CD3", "vm_CD45", "actual_T") if threshold_mode == "oracle_k" else ("vm_CD3", "actual_T")
        for model in models:
            t_m = time.time()
            for _, g in vd.groupby("field", sort=False):
                all_rows.extend(_ensemble_field_metrics(g, model, threshold_mode))
            print(f"    [M4-1B] {threshold_mode}/{model} (64 fields x 3 methods) done in {time.time() - t_m:.2f}s", flush=True)

    field_df = pd.DataFrame(all_rows)
    assert not field_df.duplicated(["study", "patient", "model", "threshold_mode", "method"]).any()

    metrics = [
        "edge_flip", "cell_flip", "order_flip",
        "single_cell_acc", "balanced_acc", "tb_order_auc",
        "edge_acc", "edge_TB_recall", "edge_TB_fn_rate", "edge_same_spec",
        "heterotypic_deficit", "abs_H_error",
        "persist_TB_miss_pair", "persist_TB_miss_pair_diff",
        "persist_TB_miss_all12", "persist_TB_miss_all12_diff",
        "pair_stable_TB_acc_gap", "pair_stable_like_acc_gap", "pair_stable_overall_acc_gap",
        "oracle_non_identifiable", "oracle_certified", "oracle_undecided", "oracle_substantive_ni_05",
        "oracle_width_primal", "r_star_zero", "r_star_frac", "r_star_margin05", "errors_ge_r_star",
    ]

    summary_rows: list[dict] = []
    for (study, threshold_mode, model), q in field_df.groupby(["study", "threshold_mode", "model"]):
        views = {tag: g.set_index("patient")[metrics].sort_index() for tag, g in q.groupby("method")}
        views["spread_minus_adjacent"] = views["spread"] - views["adjacent"]
        views["spread_minus_single"] = views["spread"] - views["single"]
        for method, v in views.items():
            row: dict = dict(
                study=study,
                threshold_mode=threshold_mode,
                model=model,
                method=method,
                patients=len(v),
            )
            if method in ("single", "adjacent", "spread"):
                sub = q[q["method"] == method]
                row["n_certified_mixed"] = int((sub["oracle_status"] == STATUS_MIXED).sum())
                row["n_certified_segregated"] = int((sub["oracle_status"] == STATUS_SEGREGATED).sum())
                row["n_proved_non_identifiable"] = int((sub["oracle_status"] == STATUS_NON_ID).sum())
                row["n_undecided"] = int((sub["oracle_status"] == STATUS_UNDECIDED).sum())
                row["n_r_star_exact"] = int(sub["r_star_zero_exact"].sum())
            else:
                row["n_certified_mixed"] = np.nan
                row["n_certified_segregated"] = np.nan
                row["n_proved_non_identifiable"] = np.nan
                row["n_undecided"] = np.nan
                row["n_r_star_exact"] = np.nan

            for mcol in metrics:
                u = v[mcol].dropna().to_numpy(dtype=float)
                mean_v, lo_v, hi_v = ci(u, ("m4_ens", study, threshold_mode, model, method, mcol))
                row[mcol] = mean_v
                row[f"{mcol}_lo"] = lo_v
                row[f"{mcol}_hi"] = hi_v
                if method in ("spread_minus_adjacent", "spread_minus_single") and mcol in (
                    "edge_flip", "persist_TB_miss_pair", "heterotypic_deficit", "single_cell_acc", "r_star_zero", "oracle_non_identifiable"
                ):
                    row[f"{mcol}_p_flip"] = flip(u, ("m4_ens_flip", study, threshold_mode, model, method, mcol))
            summary_rows.append(row)

    out_df = pd.DataFrame(summary_rows)
    for mcol in ("edge_flip", "persist_TB_miss_pair", "heterotypic_deficit", "single_cell_acc", "r_star_zero", "oracle_non_identifiable"):
        pcol = f"{mcol}_p_flip"
        hcol = f"{mcol}_p_holm"
        out_df[hcol] = np.nan
        for (_, _, _), idx in out_df.groupby(["threshold_mode", "model", "method"]).groups.items():
            pv = out_df.loc[idx, pcol].to_numpy(dtype=float)
            if np.isfinite(pv).any():
                out_df.loc[idx, hcol] = holm(pv)

    out_df.to_csv(RESULTS / "m4_ensemble_certification.csv", index=False)
    return out_df, field_df


# ---------------------------------------------------------------------------
# Part 2A: Compact Small-Round-Lymphocyte Morphotype Test (Haist Triplets)
# ---------------------------------------------------------------------------

def _hier_triplet_patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """Exact Round 37 hierarchical patient aggregation: triplet -> (t,b) -> quad -> window -> specimen -> pid."""
    cols = ["TB", "TC", "BC", "gap"]
    d1 = df.groupby(["pid", "specimen", "window", "quad", "t", "b"], sort=False)[cols].mean().reset_index()
    d2 = d1.groupby(["pid", "specimen", "window", "quad"], sort=False)[cols].mean().reset_index()
    d3 = d2.groupby(["pid", "specimen", "window"], sort=False)[cols].mean().reset_index()
    d4 = d3.groupby(["pid", "specimen"], sort=False)[cols].mean().reset_index()
    return d4.groupby("pid", sort=False)[cols].mean()


def run_part2a_mechanistic_morphotype() -> pd.DataFrame:
    """Compact Haist equidistant T-B-C morphotype control: NK vs B vs plasma vs myeloid vs stromal/tumor."""
    tm = pd.read_csv(R37_RESULTS / "triplet_measures.csv.gz")
    tc = pd.read_csv(R37_RESULTS / "triplet_classes.csv.gz")

    h_tm = tm[tm["study"] == "Haist"].copy()
    h_tc = tc[(tc["study"] == "Haist") & (tc["role"] == "C")][["window", "id", "cell_class"]].drop_duplicates()
    h_tm = h_tm.merge(h_tc, left_on=["window", "c"], right_on=["window", "id"], how="left", validate="many_to_one")
    assert h_tm["cell_class"].notna().all()

    def win_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(a > b, 1.0, np.where(a == b, 0.5, 0.0))

    morphotype_masks = [
        ("all_C", "All non-T/B comparators (benchmark)", np.ones(len(h_tm), dtype=bool)),
        ("NK", "Small round lymphocyte (CD45+ CD3- CD20-)", h_tm["cell_class"] == "NK"),
        ("plasma", "Differentiated B-lineage (eccentric nucleus)", h_tm["cell_class"] == "plasma"),
        ("macrophages", "Large myeloid phagocyte (CD45+, R37 continuity)", h_tm["cell_class"] == "macrophages"),
        ("myeloid_macrophage_DC", "Myeloid antigen-presenting (macrophages + DC)", h_tm["cell_class"].isin(["macrophages", "DC"])),
        ("granulocyte", "Polymorphonuclear leukocyte (CD45+)", h_tm["cell_class"] == "granulocyte"),
        ("stromal_vascular", "Mesenchymal / vascular (stromal, CAF, VSMC, vessel, LEC)",
         h_tm["cell_class"].isin(["stromal", "vasculature", "CAF", "LEC", "VSMC_myofibroblast"])),
        ("tumor_epithelial", "Epithelial / tumor cell (CK+ / tumor)", (h_tm["epithelial"] == 1) | (h_tm["cell_class"] == "tumor")),
    ]

    markers = [
        ("vm_CD3", "T_vm_CD3", "B_vm_CD3", "C_vm_CD3"),
        ("vm_CD45", "T_vm_CD45", "B_vm_CD45", "C_vm_CD45"),
        ("actual_CD3", "T_actual_CD3", "B_actual_CD3", "C_actual_CD3"),
    ]

    pt_tables: dict[tuple[str, str], pd.DataFrame] = {}
    meta: dict[str, dict] = {}
    for gname, gdesc, mask in morphotype_masks:
        sub = h_tm[mask].copy()
        meta[gname] = dict(
            description=gdesc,
            triplets=len(sub),
            pairs=int(sub.groupby(["window", "quad", "t", "b"]).ngroups),
            fields=int(sub["window"].nunique()),
        )
        for mname, tc_col, bc_col, cc_col in markers:
            tmp = sub[["pid", "specimen", "window", "quad", "t", "b"]].copy()
            tmp["TB"] = win_vec(sub[tc_col].to_numpy(float), sub[bc_col].to_numpy(float))
            tmp["TC"] = win_vec(sub[tc_col].to_numpy(float), sub[cc_col].to_numpy(float))
            tmp["BC"] = win_vec(sub[bc_col].to_numpy(float), sub[cc_col].to_numpy(float))
            tmp["gap"] = tmp["TC"] - tmp["TB"]
            pt_tables[(gname, mname)] = _hier_triplet_patient_table(tmp)

    rows: list[dict] = []
    for gname, gdesc, _ in morphotype_masks:
        for mname, _, _, _ in markers:
            pt = pt_tables[(gname, mname)]
            pt_act = pt_tables[(gname, "actual_CD3")]
            pt_nk = pt_tables[("NK", mname)]

            row: dict = dict(
                study="Haist",
                comparator_group=gname,
                description=gdesc,
                marker=mname,
                patients=len(pt),
                fields=meta[gname]["fields"],
                pairs=meta[gname]["pairs"],
                triplets=meta[gname]["triplets"],
            )
            for col in ("TB", "TC", "BC", "gap"):
                v = pt[col].to_numpy(float)
                row[col], row[f"{col}_lo"], row[f"{col}_hi"] = ci(v, ("m4_morph", gname, mname, col))
            row["p_flip_gap"] = flip(pt["gap"].to_numpy(float), ("m4_morph_flip_gap", gname, mname))
            row["p_flip_TC_vs_50"] = flip(pt["TC"].to_numpy(float) - 0.5, ("m4_morph_flip_tc50", gname, mname))

            common_a = pt.index.intersection(pt_act.index)
            gmm = (pt.loc[common_a, "gap"] - pt_act.loc[common_a, "gap"]).to_numpy(float)
            row["gap_minus_measured"], row["gap_minus_measured_lo"], row["gap_minus_measured_hi"] = ci(
                gmm, ("m4_morph_gmm", gname, mname)
            )
            row["p_flip_gmm"] = flip(gmm, ("m4_morph_gmm_flip", gname, mname)) if mname != "actual_CD3" else np.nan

            if gname != "NK":
                common_nk = pt.index.intersection(pt_nk.index)
                diff_tc_nk = (pt.loc[common_nk, "TC"] - pt_nk.loc[common_nk, "TC"]).to_numpy(float)
                row["n_paired_vs_NK"] = len(common_nk)
                row["TC_minus_NK"], row["TC_minus_NK_lo"], row["TC_minus_NK_hi"] = ci(
                    diff_tc_nk, ("m4_morph_vsnk", gname, mname)
                )
                row["p_flip_vs_NK"] = flip(diff_tc_nk, ("m4_morph_vsnk_flip", gname, mname))
            else:
                row["n_paired_vs_NK"] = len(pt)
                row["TC_minus_NK"] = 0.0
                row["TC_minus_NK_lo"] = 0.0
                row["TC_minus_NK_hi"] = 0.0
                row["p_flip_vs_NK"] = np.nan

            rows.append(row)

    out_df = pd.DataFrame(rows)
    primary_tiers = {"NK", "plasma", "myeloid_macrophage_DC", "granulocyte", "stromal_vascular", "tumor_epithelial"}
    out_df["p_holm_gap"] = np.nan
    out_df["p_holm_vs_NK"] = np.nan
    for mname in ("vm_CD3", "vm_CD45", "actual_CD3"):
        idx_gap = out_df.index[(out_df["marker"] == mname) & (out_df["comparator_group"].isin(primary_tiers))]
        out_df.loc[idx_gap, "p_holm_gap"] = holm(out_df.loc[idx_gap, "p_flip_gap"].to_numpy(float))
        idx_nk = out_df.index[(out_df["marker"] == mname) & (out_df["comparator_group"].isin(primary_tiers - {"NK"}))]
        out_df.loc[idx_nk, "p_holm_vs_NK"] = holm(out_df.loc[idx_nk, "p_flip_vs_NK"].to_numpy(float))

    out_df.to_csv(RESULTS / "m4_mechanistic_morphotype.csv", index=False)
    return out_df


# ---------------------------------------------------------------------------
# Part 2B: Edge-Level Spatial Error Autocorrelation & vm_CD45 Rank-Equivalence
# ---------------------------------------------------------------------------

def _field_spatial_error_stats(g: pd.DataFrame, scores: np.ndarray, model_name: str) -> dict:
    """Compute exact spatial error autocorrelation metrics & dyadic bias decomposition on one field."""
    y = g["labelT"].to_numpy(dtype=bool)
    ties = g["ties"].to_numpy(dtype=np.uint64)
    xy = g[["xum", "yum"]].to_numpy(dtype=float)
    n = len(y)
    k = int(y.sum())
    ei, ej, _ = build_edges(xy)
    m = len(ei)
    assert m > 0

    z = ranked_call(scores, k, ties)
    obs = z[ei] ^ z[ej]
    cond = conditional_heterotypic(y, z, ei, ej)

    # Exact R38 topology.py decomposition: obs - cond == single_node_term + dyadic_error_term
    err = (y != z).astype(float)
    grp = y.astype(int)
    ng = np.bincount(grp, minlength=2)
    ke = np.bincount(grp, weights=err, minlength=2)
    pe = ke / ng
    u_g, v_g = grp[ei], grp[ej]
    same = u_g == v_g
    exp_ee = pe[u_g] * pe[v_g]
    a_s = u_g[same]
    exp_ee[same] = ke[a_s] * (ke[a_s] - 1.0) / (ng[a_s] * (ng[a_s] - 1.0))
    sign_uv = 2.0 * same.astype(float) - 1.0
    single_term = float((sign_uv * (err[ei] + err[ej] - pe[u_g] - pe[v_g])).mean())
    dyadic_term = float((-2.0 * sign_uv * (err[ei] * err[ej] - exp_ee)).mean())
    excess = float(obs.mean() - cond.mean())
    assert abs(excess - (single_term + dyadic_term)) < 1e-10

    # 1. Exact within-class signed-error spatial autocorrelation rho_err_signed
    #    res_i = (z_i - y_i) - mean(z - y | y_i) == z_i - mean(z | y_i)
    res = z.astype(float).copy()
    for t in (False, True):
        res[y == t] -= res[y == t].mean()
    denom = float(np.mean(res ** 2))
    if denom > 0.0:
        ex_r = np.zeros(m, dtype=float)
        for t in (False, True):
            at = (y[ei] == t) & (y[ej] == t)
            ex_r[at] = -float(np.mean(res[y == t] ** 2)) / (int((y == t).sum()) - 1)
        rho_err_signed = float((res[ei] * res[ej] - ex_r).mean() / denom)
    else:
        rho_err_signed = np.nan

    # 2. Unsigned binary error spatial autocorrelation
    err_c = err - err.mean()
    var_e = float(np.mean(err_c ** 2))
    if var_e > 0.0:
        ex_u = -var_e / (n - 1)
        rho_err_unsigned = float((err_c[ei] * err_c[ej] - ex_u).mean() / var_e)
    else:
        rho_err_unsigned = np.nan

    # 3. Homotypic vs heterotypic edge excess co-error
    rho_err_homotypic = (
        float(((err[ei[same]] * err[ej[same]] - exp_ee[same]).mean()) / denom)
        if (same.any() and denom > 0.0)
        else np.nan
    )
    rho_err_heterotypic = (
        float(((err[ei[~same]] * err[ej[~same]] - exp_ee[~same]).mean()) / denom)
        if ((~same).any() and denom > 0.0)
        else np.nan
    )

    # 4. Continuous within-class rank spatial autocorrelation (NaN-safe for constant scores)
    rk = rankdata(scores)
    for t in (False, True):
        rk[y == t] -= rk[y == t].mean()
    rk_var = float(np.mean(rk ** 2))
    if rk_var > 0.0:
        ex_rk = np.zeros(m, dtype=float)
        for t in (False, True):
            at = (y[ei] == t) & (y[ej] == t)
            ex_rk[at] = -float(np.mean(rk[y == t] ** 2)) / (int((y == t).sum()) - 1)
        rank_spatial = float((rk[ei] * rk[ej] - ex_rk).mean() / rk_var)
    else:
        rank_spatial = np.nan

    return dict(
        study=str(g["study"].iloc[0]),
        patient=str(g["patient"].iloc[0]),
        core=str(g["core"].iloc[0]),
        field=str(g["field"].iloc[0]),
        model=model_name,
        cells=n,
        edges=m,
        has_errors=float(denom > 0.0),
        single_cell_acc=float((z == y).mean()),
        balanced_acc=float(0.5 * (z[y].mean() + 1.0 - z[~y].mean())),
        excess_heterotypic=excess,
        single_node_term=single_term,
        dyadic_error_term=dyadic_term,
        rho_err_signed=rho_err_signed,
        rho_err_unsigned=rho_err_unsigned,
        rho_err_homotypic=rho_err_homotypic,
        rho_err_heterotypic=rho_err_heterotypic,
        rank_spatial=rank_spatial,
    )


def run_part2b_spatial_error_corr() -> pd.DataFrame:
    """Quantify spatial error autocorrelation & vm_CD45 rank-equivalence across all 686 graphs."""
    base_models = ["vm_CD3", "vm_CD45", "vm_nuclei", "projected_T", "stain", "morph_center", "actual_T"]
    field_rows: list[dict] = []

    for study in STUDIES:
        df = pd.read_csv(R38_RESULTS / f"{study}_cells.csv.gz", float_precision="round_trip")
        for _, g in df.groupby("field", sort=False):
            y = g["labelT"].to_numpy(dtype=bool)
            ties = g["ties"].to_numpy(dtype=np.uint64)
            for mname in base_models:
                field_rows.append(_field_spatial_error_stats(g, g[mname].to_numpy(float), mname))
            s_cd3 = g["vm_CD3"].to_numpy(float)
            s_cd45 = g["vm_CD45"].to_numpy(float)
            src = within_class_reassign(s_cd3, s_cd45, y, ties)
            g_cf = g.copy()
            g_cf["ties"] = ties[src]
            field_rows.append(_field_spatial_error_stats(g_cf, s_cd3[src], "vm_CD3_by_vm_CD45_rank"))

    fdf = pd.DataFrame(field_rows)
    total_fields = fdf[fdf["model"] == "vm_CD3"]["field"].nunique()
    total_edges = int(fdf[fdf["model"] == "vm_CD3"]["edges"].sum())
    total_cells = int(fdf[fdf["model"] == "vm_CD3"]["cells"].sum())
    assert total_fields == 686 and total_cells == 43860 and total_edges == 243998

    metrics = [
        "single_cell_acc", "balanced_acc",
        "excess_heterotypic", "single_node_term", "dyadic_error_term",
        "rho_err_signed", "rho_err_unsigned", "rho_err_homotypic", "rho_err_heterotypic",
        "rank_spatial",
    ]
    pt_df = patient_aggregate(fdf, metrics + ["has_errors"], group_cols=("study", "model"), patient_col="patient", core_col="core")

    summary_rows: list[dict] = []
    for (study, mname), g in pt_df.groupby(["study", "model"]):
        sub_f = fdf[(fdf["study"] == study) & (fdf["model"] == mname)]
        row: dict = dict(
            study=study,
            model=mname,
            patients_total=len(g),
            patients_with_errors=int(g["rho_err_signed"].notna().sum()),
            fields_total=len(sub_f),
            fields_with_errors=int(sub_f["has_errors"].sum()),
            edges=int(sub_f["edges"].sum()),
        )
        for mcol in metrics:
            v = g[mcol].dropna().to_numpy(float)
            row[mcol], row[f"{mcol}_lo"], row[f"{mcol}_hi"] = ci(v, ("m4_err", study, mname, mcol))
            if mcol in ("rho_err_signed", "excess_heterotypic", "dyadic_error_term", "rank_spatial"):
                row[f"{mcol}_p_flip"] = flip(v, ("m4_err_flip", study, mname, mcol))
            if mcol == "rho_err_signed":
                st = sign_test(v)
                row["rho_err_signed_median"] = float(np.median(v)) if v.size else np.nan
                row["rho_err_signed_pos"] = int(st["positive"])
                row["rho_err_signed_neg"] = int(st["negative"])
                row["rho_err_signed_p_sign"] = float(st["p_sign"])
        summary_rows.append(row)

    contrasts = [
        ("vm_CD3_minus_vm_CD45_rank", "vm_CD3", "vm_CD3_by_vm_CD45_rank"),
        ("vm_CD3_minus_morph_center", "vm_CD3", "morph_center"),
        ("vm_CD3_minus_actual_T", "vm_CD3", "actual_T"),
    ]
    for study in STUDIES:
        for cname, m1, m2 in contrasts:
            g1 = pt_df[(pt_df["study"] == study) & (pt_df["model"] == m1)].set_index("patient")
            g2 = pt_df[(pt_df["study"] == study) & (pt_df["model"] == m2)].set_index("patient")
            common = g1.index.intersection(g2.index)
            diff = g1.loc[common, metrics] - g2.loc[common, metrics]
            row = dict(
                study=study,
                model=cname,
                patients_total=len(common),
                patients_with_errors=int(diff["rho_err_signed"].notna().sum()),
                fields_total=int(fdf[(fdf["study"] == study) & (fdf["model"] == m1)]["field"].nunique()),
                fields_with_errors=np.nan,
                edges=int(fdf[(fdf["study"] == study) & (fdf["model"] == m1)]["edges"].sum()),
            )
            for mcol in metrics:
                v = diff[mcol].dropna().to_numpy(float)
                row[mcol], row[f"{mcol}_lo"], row[f"{mcol}_hi"] = ci(v, ("m4_err_diff", study, cname, mcol))
                if mcol in ("rho_err_signed", "excess_heterotypic", "dyadic_error_term", "rank_spatial"):
                    row[f"{mcol}_p_flip"] = flip(v, ("m4_err_diff_flip", study, cname, mcol))
                if mcol == "rho_err_signed":
                    st = sign_test(v)
                    row["rho_err_signed_median"] = float(np.median(v)) if v.size else np.nan
                    row["rho_err_signed_pos"] = int(st["positive"])
                    row["rho_err_signed_neg"] = int(st["negative"])
                    row["rho_err_signed_p_sign"] = float(st["p_sign"])
            summary_rows.append(row)

    out_df = pd.DataFrame(summary_rows)
    for mcol in ("rho_err_signed", "excess_heterotypic", "dyadic_error_term", "rank_spatial"):
        pcol = f"{mcol}_p_flip"
        hcol = f"{mcol}_p_holm"
        out_df[hcol] = np.nan
        for _, idx in out_df.groupby("model").groups.items():
            pv = out_df.loc[idx, pcol].to_numpy(float)
            if np.isfinite(pv).any():
                out_df.loc[idx, hcol] = holm(pv)
    out_df["rho_err_signed_p_sign_holm"] = np.nan
    for _, idx in out_df.groupby("model").groups.items():
        pv = out_df.loc[idx, "rho_err_signed_p_sign"].to_numpy(float)
        if np.isfinite(pv).any():
            out_df.loc[idx, "rho_err_signed_p_sign_holm"] = holm(pv)

    out_df.to_csv(RESULTS / "m4_spatial_error_corr.csv", index=False)
    return out_df


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== Running M4 Part 1A: Stability Corollary (phase & cycle, k=0 fix) ===", flush=True)
    t1 = time.time()
    s1 = run_part1a_stability_corollary()
    print(f"  Saved m4_stability_corollary.csv ({len(s1)} rows) in {time.time() - t1:.2f}s", flush=True)

    print("=== Running M4 Part 1B: Ensemble Certification (vm_dense 64 fields via M1 solver) ===", flush=True)
    t2 = time.time()
    s2, _ = run_part1b_ensemble_certification()
    print(f"  Saved m4_ensemble_certification.csv ({len(s2)} rows) in {time.time() - t2:.2f}s", flush=True)

    print("=== Running M4 Part 2A: Compact Morphotype Control (Haist NK vs B/myeloid/tumor) ===", flush=True)
    t3 = time.time()
    s3 = run_part2a_mechanistic_morphotype()
    print(f"  Saved m4_mechanistic_morphotype.csv ({len(s3)} rows) in {time.time() - t3:.2f}s", flush=True)

    print("=== Running M4 Part 2B: Spatial Error Autocorrelation & vm_CD45 Rank-Equivalence (686 graphs) ===", flush=True)
    t4 = time.time()
    s4 = run_part2b_spatial_error_corr()
    print(f"  Saved m4_spatial_error_corr.csv ({len(s4)} rows) in {time.time() - t4:.2f}s", flush=True)

    print(f"=== Module M4 Complete in {time.time() - t0:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()

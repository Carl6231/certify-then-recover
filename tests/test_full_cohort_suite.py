"""Independent M1–M10 tests against derived tables and optional cohort inputs."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certify_then_recover.stats_utils import (
    BENCHMARK_ROOT, RESULTS as RES, R37_RESULTS as R37_RES, R38_RESULTS as R38_RES, STUDIES,
    flip, holm, patient_weights,
)
from certify_then_recover.certify import (
    conformal_quantile,
    fit_split_conformal,
    make_5fold_patient_splits,
    prepare_fields,
    solve_patient_pooled_bounds,
)
from certify_then_recover.identification import (
    STATUS_MIXED,
    STATUS_NON_ID,
    STATUS_SEGREGATED,
    STATUS_UNDECIDED,
    FieldGraph,
    dyadic_error_corr,
    hypergeom_null_var,
    load_fields,
    mixing_stats,
    ranked_labels,
    solve_bounds,
    solve_radius,
)

ROSTER = BENCHMARK_ROOT / "round12_celltyping_20261202/results/immunocto_patients.csv"
NICHE = R38_RES.parent / "data" / "niche"
CELLS = [R38_RES / f"{study}_cells.csv.gz" for study in STUDIES]
ADJACENCY = [R38_RES / f"{study}_adjacency.csv.gz" for study in STUDIES]


def _require_inputs(*paths: Path) -> None:
    """Skip only tests that need missing upstream data. Bad data must fail."""
    for path in paths:
        if not path.is_file():
            pytest.skip(f"Missing {path.relative_to(BENCHMARK_ROOT)} under CTR_BENCHMARK_ROOT")


# ---------------------------------------------------------------------------
# Completely independent brute-force helper (does NOT call identification.brute_force_all_states)
# ---------------------------------------------------------------------------

def _independent_enumerate(graph: FieldGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent bit-enumeration of all 2^n binary label vectors on graph."""
    n = graph.n
    assert n <= 12
    eu, ev = graph.edges_u, graph.edges_v
    m = graph.m
    n_states = 1 << n
    Y = np.empty((n_states, n), dtype=np.int8)
    for bit in range(n):
        Y[:, bit] = (np.arange(n_states, dtype=np.int32) >> bit) & 1
    H = (Y[:, eu] != Y[:, ev]).sum(axis=1) / float(m)
    K = Y.sum(axis=1)
    H_mix = np.where((K > 0) & (K < n), 2.0 * K * (n - K) / float(n * (n - 1)), 0.0)
    D = H - H_mix
    # Exact variance per k directly from enumerated states of size k (zero formula reuse!)
    sig_by_k = np.zeros(n + 1, dtype=float)
    for k in range(1, n):
        hk = H[K == k]
        sig_by_k[k] = float(np.sqrt(np.mean((hk - hk.mean()) ** 2)))
    sig = sig_by_k[K]
    Z = np.where(sig > 1e-12, D / np.where(sig > 1e-12, sig, 1.0), 0.0)
    return Y, H, D, Z


@pytest.fixture(scope="module")
def all_graphs() -> list[FieldGraph]:
    _require_inputs(*CELLS, *ADJACENCY)
    return load_fields(verify_against_r38=True)


@pytest.fixture(scope="module")
def small_sample_graphs(all_graphs: list[FieldGraph]) -> list[FieldGraph]:
    """Fresh deterministic random sample of 16 small fields (n <= 12) across all 3 cohorts."""
    small = [g for g in all_graphs if g.n <= 12]
    rng = np.random.default_rng(2026121599)
    idx = rng.choice(len(small), size=min(16, len(small)), replace=False)
    return [small[int(i)] for i in sorted(idx)]


# ---------------------------------------------------------------------------
# 1. M1 Solver & stats_utils Independent Verification
# ---------------------------------------------------------------------------

def test_stats_utils_holm_nan_safe() -> None:
    """Verify stats_utils.holm fixes R37 NaN-inflation bug and preserves step-down monotonicity."""
    # Exact regression case from Phase 1 audit (#12)
    np.testing.assert_allclose(holm([0.01, np.nan, 0.02]), [0.02, np.nan, 0.02], equal_nan=True, atol=1e-12)
    np.testing.assert_allclose(holm([np.nan, np.nan]), [np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(
        holm([0.005, 0.02, np.nan, 0.03, np.inf]),
        [0.015, 0.04, np.nan, 0.04, np.nan],
        equal_nan=True,
        atol=1e-12,
    )
    np.testing.assert_allclose(holm([0.2, 0.01, 0.021]), [0.2, 0.03, 0.042], atol=1e-12)


def test_stats_utils_flip_exact() -> None:
    """Verify exact sign-flip p-values against independent 2^n enumeration."""
    rng = np.random.default_rng(12345)
    for n in (5, 8, 12):
        v = rng.normal(loc=0.3, scale=1.0, size=n)
        # Independent exact enumeration
        signs = np.array([[(m >> i) & 1 for i in range(n)] for m in range(1 << n)], dtype=float) * 2.0 - 1.0
        sums = np.abs(signs @ v)
        obs = abs(float(v.sum())) - 1e-11
        p_exp = float(np.mean(sums >= obs))
        assert abs(flip(v, "test_exact") - p_exp) < 1e-12
    # Exact zeros dropped without changing exact p-value
    assert flip([0.0, 0.0, 0.0], "zeros") == 1.0
    assert abs(flip([1.0, 1.0, 1.0, 1.0, 0.0], "with_zero") - 0.125) < 1e-12


def test_m1_independent_bruteforce_bounds_and_variance(small_sample_graphs: list[FieldGraph]) -> None:
    """Independent brute-force verification of variance, Forward, Inverse exact, L0, L1, and L2."""
    rng = np.random.default_rng(20261215)
    for g in small_sample_graphs:
        Y, H, D, _ = _independent_enumerate(g)
        y_true = g.y_true
        k_true = int(y_true.sum())
        y_hat = ranked_labels(g.scores["vm_CD3"], k_true, g.ties)
        fp = int(((y_hat == 1) & (y_true == 0)).sum())
        fn = int(((y_hat == 0) & (y_true == 1)).sum())

        # 1. Exact hypergeometric variance vs empirical enumeration variance
        for k in range(1, g.n):
            var_enum = float(np.var(H[Y.sum(axis=1) == k], ddof=0))
            var_m1 = hypergeom_null_var(g.n, g.m, g.degree, k)
            assert abs(var_enum - var_m1) < 1e-11, f"Variance mismatch on {g.field} k={k}"

        # 2. Forward-Audit exact (FP, FN)
        xf = np.bitwise_xor(Y, y_true[None, :])
        mf = (xf[:, y_true == 0].sum(axis=1) == fp) & (xf[:, y_true == 1].sum(axis=1) == fn)
        rf = solve_bounds(g, y_true, mode="forward", b_fp=fp, b_fn=fn, exact_counts=True, need_tight_bounds=True)
        assert abs(rf.L_dual - D[mf].min()) < 1e-9
        assert abs(rf.L_primal - D[mf].min()) < 1e-9
        assert abs(rf.U_primal - D[mf].max()) < 1e-9
        assert abs(rf.U_dual - D[mf].max()) < 1e-9

        # 3. Inverse exact (FP, FN)
        xi = np.bitwise_xor(Y, y_hat[None, :])
        i_fp = xi[:, y_hat == 1].sum(axis=1)
        i_fn = xi[:, y_hat == 0].sum(axis=1)
        mi = (i_fp == fp) & (i_fn == fn)
        ri = solve_bounds(g, y_hat, mode="inverse", b_fp=fp, b_fn=fn, exact_counts=True, need_tight_bounds=True)
        assert abs(ri.L_dual - D[mi].min()) < 1e-9
        assert abs(ri.U_dual - D[mi].max()) < 1e-9

        # 4. Inverse L0 variable-k one-hot b_t (+ b_total)
        bfp_b = max(1, min(int(y_hat.sum()), 2))
        bfn_b = max(1, min(g.n - int(y_hat.sum()), 2))
        btot = max(1, bfp_b + bfn_b - 1)
        m0 = (i_fp <= bfp_b) & (i_fn <= bfn_b) & ((i_fp + i_fn) <= btot)
        r0 = solve_bounds(
            g, y_hat, mode="inverse", b_fp=bfp_b, b_fn=bfn_b, b_total=btot,
            exact_counts=False, need_tight_bounds=True,
        )
        assert abs(r0.L_dual - D[m0].min()) < 1e-9
        assert abs(r0.U_dual - D[m0].max()) < 1e-9

        # 5. Inverse L1 linear cell-risk weights
        p_err = rng.uniform(0.06, 0.45, size=g.n)
        w = -np.log(p_err)
        w_vals = xi @ w
        w_bud = float(np.quantile(w_vals[m0], 0.55))
        m1 = m0 & (w_vals <= w_bud + 1e-9)
        r1 = solve_bounds(
            g, y_hat, mode="inverse", b_fp=bfp_b, b_fn=bfn_b, b_total=btot,
            exact_counts=False, cell_weights=w, weight_budget=w_bud, need_tight_bounds=True,
        )
        assert abs(r1.L_dual - D[m1].min()) < 1e-8
        assert abs(r1.U_dual - D[m1].max()) < 1e-8

        # 6. Inverse L2 dyadic error-correlation constraints
        rho_all = np.array([dyadic_error_corr(g, xi[s], p_err) for s in np.flatnonzero(m1)], dtype=float)
        idx_m1 = np.flatnonzero(m1)
        rho_l, rho_u = float(np.quantile(rho_all, 0.25)), float(np.quantile(rho_all, 0.75))
        keep_l2 = (rho_all >= rho_l - 1e-9) & (rho_all <= rho_u + 1e-9)
        if keep_l2.any():
            d_l2 = D[idx_m1[keep_l2]]
            r2 = solve_bounds(
                g, y_hat, mode="inverse", b_fp=bfp_b, b_fn=bfn_b, b_total=btot,
                exact_counts=False, cell_weights=w, weight_budget=w_bud,
                p_err=p_err, rho_bounds=(rho_l, rho_u), need_tight_bounds=True,
            )
            assert abs(r2.L_dual - d_l2.min()) < 1e-7
            assert abs(r2.U_dual - d_l2.max()) < 1e-7
            # Verify primal witnesses satisfy ALL constraints including L2
            for wy in (r2.witness_min, r2.witness_max):
                assert wy is not None
                wx = np.bitwise_xor(y_hat, wy)
                assert int(wx[y_hat == 1].sum()) <= bfp_b
                assert int(wx[y_hat == 0].sum()) <= bfn_b
                assert int(wx.sum()) <= btot
                assert float(np.dot(w, wx)) <= w_bud + 1e-6
                rho_w = dyadic_error_corr(g, wx, p_err)
                assert rho_l - 1e-6 <= rho_w <= rho_u + 1e-6


def test_m1_independent_bruteforce_radii(small_sample_graphs: list[FieldGraph]) -> None:
    """Independent brute-force verification of all 4 radius definitions (r_zero, r_band05, r_opp05, r_z2)."""
    for g in small_sample_graphs:
        Y, _, D, Z = _independent_enumerate(g)
        z_vec = ranked_labels(g.scores["vm_CD3"], int(g.y_true.sum()), g.ties)
        ham = np.bitwise_xor(Y, z_vec[None, :]).sum(axis=1)
        st = mixing_stats(g, z_vec)
        d0, z0 = float(st["D"]), float(st["Z"])

        def exact_min(cond: np.ndarray) -> int | None:
            return int(ham[cond].min()) if cond.any() else None

        exp_r0 = 0 if abs(d0) <= 1e-11 else exact_min((D <= 1e-11) if d0 > 0 else (D >= -1e-11))
        exp_rb = 0 if abs(d0) <= 0.05 + 1e-11 else exact_min((D <= 0.05 + 1e-11) if d0 > 0 else (D >= -0.05 - 1e-11))
        exp_ro = 0 if abs(d0) <= 1e-11 else exact_min((D <= -0.05 + 1e-11) if d0 > 0 else (D >= 0.05 - 1e-11))
        exp_rz = 0 if abs(z0) <= 2.0 + 1e-11 else exact_min((Z <= 2.0 + 1e-11) if z0 > 0 else (Z >= -2.0 - 1e-11))

        for mode, exp, kw in [
            ("zero", exp_r0, {}),
            ("band", exp_rb, {"delta": 0.05}),
            ("opposite", exp_ro, {"delta": 0.05}),
            ("z_band", exp_rz, {"tau": 2.0}),
        ]:
            res = solve_radius(g, z_vec, target_mode=mode, **kw)
            assert res.certified_exact, f"{mode} not exact on small field {g.field}"
            assert res.radius == exp, f"{mode} mismatch on {g.field}: got {res.radius}, expected {exp}"
            exp_lb = (g.n + 1) if exp is None else exp
            assert res.radius_lb == exp_lb, f"{mode} radius_lb mismatch on {g.field}: got {res.radius_lb}, expected {exp_lb}"


def test_m2_field_bounds_invariants_and_witnesses(all_graphs: list[FieldGraph]) -> None:
    """Verify 4-status & ordering invariants on all 2,744 m2_field_bounds rows + fresh witness feasibility."""
    fb = pd.read_csv(RES / "m2_field_bounds.csv.gz")
    assert len(fb) == 686 * 4
    tol = 1e-8
    for pref in ("fwd", "inv"):
        ld, lp, up, ud = fb[f"{pref}_L_dual"], fb[f"{pref}_L_primal"], fb[f"{pref}_U_primal"], fb[f"{pref}_U_dual"]
        assert np.isfinite(ld).all() and np.isfinite(lp).all() and np.isfinite(up).all() and np.isfinite(ud).all()
        assert (ld <= lp + tol).all()
        assert (lp <= up + tol).all()
        assert (up <= ud + tol).all()
        target = fb["D_pred"] if pref == "fwd" else fb["D_true"]
        assert (ld - tol <= target).all() and (target <= ud + tol).all()
        st = fb[f"{pref}_status"]
        assert (ld[st == STATUS_MIXED] > 1e-9).all()
        assert (ud[st == STATUS_SEGREGATED] < -1e-9).all()
        assert (lp[st == STATUS_NON_ID] <= 1e-9).all() and (up[st == STATUS_NON_ID] >= -1e-9).all()
    assert int((fb[fb.model != "actual_T"]["fwd_status"] == STATUS_UNDECIDED).sum()) == 0
    assert int((fb["inv_status"] == STATUS_UNDECIDED).sum()) == 0

    # Re-solve 10 random medium/large fields and check primal witnesses obey exact (FP, FN) and match stored bounds
    gmap = {(g.study, g.field): g for g in all_graphs}
    rng = np.random.default_rng(777)
    vm_fb = fb[fb.model == "vm_CD3"].reset_index(drop=True)
    for idx in rng.choice(len(vm_fb), size=10, replace=False):
        r = vm_fb.iloc[int(idx)]
        g = gmap[(r.study, r.field)]
        y_hat = ranked_labels(g.scores["vm_CD3"], int(g.y_true.sum()), g.ties)
        res = solve_bounds(g, y_hat, mode="inverse", b_fp=int(r.fp), b_fn=int(r.fn), exact_counts=True, need_tight_bounds=True, time_limit=1.0)
        assert res.witness_min is not None and res.witness_max is not None
        for wy in (res.witness_min, res.witness_max):
            x = np.bitwise_xor(y_hat, wy)
            assert int(x[y_hat == 1].sum()) == int(r.fp)
            assert int(x[y_hat == 0].sum()) == int(r.fn)
        assert res.L_dual - 1e-7 <= r.D_true <= res.U_dual + 1e-7


def test_m1_radius_table_and_phase_transition_soundness() -> None:
    """Audit m1_radius.csv.gz (3,430 rows) and verify m1_phase_transition strictly uses proved radius_lb."""
    rad = pd.read_csv(RES / "m1_radius.csv.gz")
    pt = pd.read_csv(RES / "m1_phase_transition.csv")
    assert len(rad) == 686 * 5

    # 1. Soundness invariants on radius_lb vs radius across all 4 radii
    for col in ("r_zero", "r_band05", "r_opp05", "r_z2"):
        s = rad[rad[col] != -2]
        assert ((s[col] < 0) | (s[f"{col}_lb"] <= s[col])).all(), f"{col}_lb > {col}"
        assert ((s[f"{col}_exact"] == 0) | (s[col] < 0) | (s[f"{col}_lb"] == s[col])).all(), f"{col} exact lb!=ub"
        unr = s[s[f"{col}_method"] == "unreachable"]
        assert (unr[f"{col}_lb"] == unr["n"] + 1).all(), f"{col} unreachable lb != n+1"
    assert int((rad.r_band05_exact == 0).sum()) == 0
    assert (rad[rad.r_zero >= 0].r_band05_lb <= rad[rad.r_zero >= 0].r_zero).all()
    m_zo = rad[(rad.r_opp05 >= 0) & (rad.r_zero >= 0)]
    assert (m_zo.r_zero_lb <= m_zo.r_opp05).all()

    # 2. Exact independent recomputation of every cert_lb, cert_ub, and undecided count in m1_phase_transition.csv
    for r in pt.itertuples(index=False):
        df_s = rad[rad.source == r.source]
        if r.scope == "all_cohorts":
            sub_r = df_s
        elif r.scope in ("Orion", "Schurch", "Haist"):
            sub_r = df_s[df_s.study == r.scope]
        elif r.scope == "substantive_D05":
            sub_r = df_s[df_s.abs_D_ge_05 == 1]
        elif r.scope == "significant_Z2":
            sub_r = df_s[df_s.abs_Z_ge_2 == 1]
        else:
            continue
        B = np.floor(sub_r["n"].to_numpy(int) * (1.0 - r.accuracy) + 1e-12).astype(int)
        nontriv = B >= 1
        for col, lab in [("r_zero", "cert_zero"), ("r_band05", "cert_band05"), ("r_opp05", "cert_opp05"), ("r_z2", "cert_z2")]:
            rv = sub_r[col].to_numpy(int)
            if (rv == -2).all():
                continue
            rlb = sub_r[f"{col}_lb"].to_numpy(int)
            meth = sub_r[f"{col}_method"].to_numpy(str)
            cert_lb = (meth == "unreachable") | (B < rlb)
            cert_ub = (meth == "unreachable") | ((meth == "undecided") & (rv < 0)) | ((rv >= 0) & (B < rv)) | cert_lb
            undec = cert_ub & (~cert_lb)
            assert int(cert_lb.sum()) == int(getattr(r, f"{lab}_all_count"))
            assert int(cert_ub.sum()) == int(getattr(r, f"{lab}_ub_all_count"))
            assert int(undec.sum()) == int(getattr(r, f"{lab}_all_undecided"))
            if nontriv.any():
                assert int(cert_lb[nontriv].sum()) == int(getattr(r, f"{lab}_nontriv_count"))
                assert int(cert_ub[nontriv].sum()) == int(getattr(r, f"{lab}_ub_nontriv_count"))
                assert int(undec[nontriv].sum()) == int(getattr(r, f"{lab}_nontriv_undecided"))

    # 3. Verify headline vm_CD3 phase-transition points have exact/sound bracketing
    pt_vm = pt[(pt.source == "vm_CD3") & (pt.scope == "all_cohorts")].set_index("accuracy")
    assert int(pt_vm.at[0.90, "cert_zero_nontriv_count"]) == 33 and int(pt_vm.at[0.90, "cert_zero_nontriv_undecided"]) == 2
    assert int(pt_vm.at[0.95, "cert_zero_nontriv_count"]) == 142 and int(pt_vm.at[0.95, "cert_zero_nontriv_undecided"]) == 0
    assert int(pt_vm.at[0.97, "cert_zero_nontriv_count"]) == 200 and int(pt_vm.at[0.97, "cert_zero_nontriv_undecided"]) == 0


# ---------------------------------------------------------------------------
# 2. M2 Audit Summary & Patient-Level Aggregation Theorem
# ---------------------------------------------------------------------------

def test_m2_headline_numbers_and_patient_aggregation() -> None:
    """Independently verify M2 headline counts, Q_w Holm significance, and W_p = sum a_{pw} W_w."""
    fb = pd.read_csv(RES / "m2_field_bounds.csv.gz")
    asum = pd.read_csv(RES / "m2_audit_summary.csv")
    ps = pd.read_csv(RES / "m2_patient_scaling.csv")

    vm = fb[fb.model == "vm_CD3"].copy()
    vm_all = asum[(asum.model == "vm_CD3") & (asum.study == "ALL")].iloc[0]
    assert int(vm.inv_non_id.sum()) == int(vm_all.inv_non_id_fields) == 674
    assert int(vm.fwd_non_id.sum()) == int(vm_all.fwd_non_id_fields) == 677
    assert int(vm.inv_sub05.sum()) == int(vm_all.inv_sub05_fields) == 634
    assert int(vm.inv_z2.sum()) == int(vm_all.inv_z2_fields) == 580
    assert int(vm.true_mixed.sum()) == 311 and int(vm.flip_mixed_to_seg.sum()) == 236
    assert int(vm.true_seg.sum()) == 374 and int(vm.flip_seg_to_mixed.sum()) == 81

    # Verify Q_diff Holm significance in all 3 cohorts (both primal span and dual span!)
    vm_cohorts = asum[(asum.model == "vm_CD3") & (asum.study.isin(["Orion", "Schurch", "Haist"]))]
    np.testing.assert_allclose(vm_cohorts.Q_diff_p_holm.to_numpy(), holm(vm_cohorts.Q_diff_p_flip.to_numpy()), atol=1e-12)
    assert (vm_cohorts.Q_diff_pt < 0).all()
    assert (vm_cohorts.Q_diff_p_holm < 0.05).all()
    np.testing.assert_allclose(vm_cohorts.Q_diff_dual_p_holm.to_numpy(), holm(vm_cohorts.Q_diff_dual_p_flip.to_numpy()), atol=1e-12)
    assert (vm_cohorts.Q_diff_dual_pt < 0).all()
    assert (vm_cohorts.Q_diff_dual_p_holm < 0.05).all()

    # Verify Patient-Level Aggregation Theorem identity W_p == sum a_{pw} W_w
    vm_ps = ps[(ps.model == "vm_CD3") & (ps.weight_scheme == "core_nested")]
    assert len(vm_ps) == 112
    assert int(vm_ps.pt_non_id.sum()) == 109
    assert int(vm_ps.pt_sub05.sum()) == 106
    vm["a_pw"] = patient_weights(vm, "patient", "core")
    for r in vm_ps.itertuples(index=False):
        g = vm[(vm.study == r.study) & (vm.patient == r.patient)]
        a = g["a_pw"].to_numpy(float)
        assert abs(a.sum() - 1.0) < 1e-12
        assert abs(float(np.dot(a, g["inv_width_dual"])) - r.W_p_dual) < 1e-11
        assert abs(float(np.dot(a, g["inv_width_primal"])) - r.W_p_primal) < 1e-11
        assert r.L_dual_p - 1e-8 <= r.D_true_p <= r.U_dual_p + 1e-8


# ---------------------------------------------------------------------------
# 3. M3 Conformal Validity, Zero Leakage & Nesting Audit
# ---------------------------------------------------------------------------

def test_m3_conformal_quantile_formula() -> None:
    """Verify exact finite-sample order statistic ceil((N_cal + 1) * (1 - alpha))."""
    assert math.isinf(conformal_quantile(np.arange(1, 9, dtype=float), alpha=0.10))  # n=8 -> ceil(9*0.9)=9 > 8 -> inf
    assert conformal_quantile(np.arange(1, 10, dtype=float), alpha=0.10) == 9.0      # n=9 -> ceil(10*0.9)=9 -> s[8]
    assert conformal_quantile(np.arange(1, 11, dtype=float), alpha=0.10) == 10.0     # n=10 -> ceil(11*0.9)=10 -> s[9]
    assert conformal_quantile(np.arange(1, 20, dtype=float), alpha=0.10) == 18.0     # n=19 -> ceil(20*0.9)=18 -> s[17]


def test_m3_zero_test_patient_leakage() -> None:
    """Active perturbation test: flipping ALL test-patient y_true labels must not change any calibrated parameter across all 5 budget modes."""
    _require_inputs(*CELLS, R38_RES / "phase_readings.csv.gz", R38_RES / "cycle_readings.csv.gz")
    fields, extras = prepare_fields(verify_against_r38=False)
    orion = [g for g in fields if g.study == "Orion"]
    splits = make_5fold_patient_splits([g.patient for g in orion], tag="leakage_check", min_cal=10)
    tr_p, cal_p, te_p = splits[0]
    assert tr_p.isdisjoint(cal_p) and tr_p.isdisjoint(te_p) and cal_p.isdisjoint(te_p)

    tr_f = [g for g in orion if g.patient in tr_p]
    cal_f = [g for g in orion if g.patient in cal_p]
    te_f = [g for g in orion if g.patient in te_p]
    sfn = lambda g: g.scores["vm_CD3"]

    for mode in ("worst_window", "size_aware", "total_error_window", "patient_pooled", "total_error_pooled"):
        cal_clean = fit_split_conformal(tr_f, cal_f, extras, sfn, rule="youden_raw", l0_mode=mode, alpha=0.10)
        te_out_clean = [(cal_clean["eval_field_state"](g)["yh"], cal_clean["eval_field_state"](g)["p"]) for g in te_f]

        # Corrupt test-patient ground truth y_true (invert every test cell label!) and verify zero effect
        saved = [g.y_true.copy() for g in te_f]
        try:
            for g in te_f:
                g.y_true = (1 - g.y_true).astype(np.int8)
            cal_corrupt = fit_split_conformal(tr_f, cal_f, extras, sfn, rule="youden_raw", l0_mode=mode, alpha=0.10)
            assert cal_clean["q0_solo"] == cal_corrupt["q0_solo"]
            assert cal_clean["q_joint"] == cal_corrupt["q_joint"]
            assert cal_clean["pi_fp"] == cal_corrupt["pi_fp"] and cal_clean["pi_fn"] == cal_corrupt["pi_fn"]
            assert cal_clean["rho0"] == cal_corrupt["rho0"]
            for (yh0, p0), g in zip(te_out_clean, te_f):
                st1 = cal_corrupt["eval_field_state"](g)
                np.testing.assert_array_equal(yh0, st1["yh"])
                np.testing.assert_allclose(p0, st1["p"], atol=1e-12)
        finally:
            for g, y0 in zip(te_f, saved):
                g.y_true = y0


def test_m3_v2_lp_dual_bounds_bruteforce(all_graphs: list[FieldGraph], small_sample_graphs: list[FieldGraph]) -> None:
    """Independent brute-force verification of lp_knapsack_dual_bounds and lp_pooled_edge_cut_bounds (single & multi-window)."""
    from certify_then_recover.certify import lp_knapsack_dual_bounds, lp_pooled_edge_cut_bounds

    rng = np.random.default_rng(202612169)
    for g in small_sample_graphs:
        Y, _, D, _ = _independent_enumerate(g)
        z = ranked_labels(g.scores["vm_CD3"], int(g.y_true.sum()), g.ties)
        w = -np.log(rng.uniform(0.05, 0.45, size=g.n))
        X = np.bitwise_xor(Y, z[None, :])
        fp_arr = X[:, z == 1].sum(axis=1)
        fn_arr = X[:, z == 0].sum(axis=1)
        tot_arr = X.sum(axis=1)
        w_arr = X @ w
        khat, bhat = int(z.sum()), g.n - int(z.sum())
        for bfp, bfn, btot, use_l1 in [
            (min(khat, 2), min(bhat, 2), None, False),
            (min(khat, 3), min(bhat, 3), 2, False),
            (khat, bhat, min(g.n, 3), True),
        ]:
            ok = (fp_arr <= bfp) & (fn_arr <= bfn)
            if btot is not None:
                ok &= (tot_arr <= btot)
            bs = float(np.quantile(w_arr[ok], 0.55)) if use_l1 else None
            if bs is not None:
                ok &= (w_arr <= bs + 1e-9)
            lo_e, hi_e = float(D[ok].min()), float(D[ok].max())
            lk, uk = lp_knapsack_dual_bounds([g], np.ones(1), [z], [w], bfp, bfn, bs, btot)
            le, ue = lp_pooled_edge_cut_bounds([g], np.ones(1), [z], [w], bfp, bfn, bs, btot)
            assert lk <= lo_e + 1e-8 and uk >= hi_e - 1e-8
            assert le <= lo_e + 1e-8 and ue >= hi_e - 1e-8

    # Multi-window pooled brute-force test on 2-field pairs (n <= 7 each)
    tiny = [g for g in all_graphs if g.n <= 7][:4]
    for idx_p in range(0, len(tiny), 2):
        g1, g2 = tiny[idx_p], tiny[idx_p + 1]
        Y1, _, D1, _ = _independent_enumerate(g1)
        Y2, _, D2, _ = _independent_enumerate(g2)
        z1 = ranked_labels(g1.scores["vm_CD3"], int(g1.y_true.sum()), g1.ties)
        z2 = ranked_labels(g2.scores["vm_CD3"], int(g2.y_true.sum()), g2.ties)
        w1 = -np.log(rng.uniform(0.08, 0.40, size=g1.n))
        w2 = -np.log(rng.uniform(0.08, 0.40, size=g2.n))
        a_norm = np.array([0.4, 0.6])
        X1 = np.bitwise_xor(Y1, z1[None, :]); X2 = np.bitwise_xor(Y2, z2[None, :])
        FP = X1[:, z1 == 1].sum(axis=1)[:, None] + X2[:, z2 == 1].sum(axis=1)[None, :]
        FN = X1[:, z1 == 0].sum(axis=1)[:, None] + X2[:, z2 == 0].sum(axis=1)[None, :]
        RK = (X1 @ w1)[:, None] + (X2 @ w2)[None, :]
        DJ = a_norm[0] * D1[:, None] + a_norm[1] * D2[None, :]
        for bfp, bfn, btot, use_l1 in [(2, 2, None, False), (3, 3, 2, False), (3, 3, 3, True)]:
            ok = (FP <= bfp) & (FN <= bfn)
            if btot is not None:
                ok &= ((FP + FN) <= btot)
            bs = float(np.quantile(RK[ok], 0.5)) if use_l1 else None
            if bs is not None:
                ok &= (RK <= bs + 1e-9)
            lo_e, hi_e = float(DJ[ok].min()), float(DJ[ok].max())
            lk, uk = lp_knapsack_dual_bounds([g1, g2], a_norm, [z1, z2], [w1, w2], bfp, bfn, bs, btot)
            le, ue = lp_pooled_edge_cut_bounds([g1, g2], a_norm, [z1, z2], [w1, w2], bfp, bfn, bs, btot)
            assert lk <= lo_e + 1e-8 and uk >= hi_e - 1e-8
            assert le <= lo_e + 1e-8 and ue >= hi_e - 1e-8


def test_m3_conformal_patients_soundness_and_nesting(all_graphs: list[FieldGraph]) -> None:
    """Verify M3 v2 soundness, split invariance across 5 modes, 6-way partition, l_min_exact & dual+primal nesting."""
    m3p = pd.read_csv(RES / "m3_conformal_patients.csv.gz")
    m3s = pd.read_csv(RES / "m3_conformal_summary.csv")
    assert len(m3p) == 16576 and len(m3s) == 444
    expected_modes = ["patient_pooled", "size_aware", "total_error_pooled", "total_error_window", "worst_window"]
    assert sorted(m3p.budget_mode.unique().tolist()) == expected_modes
    assert {"mean_primal_width_pt", "primal_width_red_vs_L0j", "primal_width_red_vs_L0s"}.issubset(m3s.columns)

    # Split invariance across all 5 budget modes and tiers
    grp_inv = m3p.groupby(["study", "model", "rule", "patient"])
    assert int((grp_inv["fold"].nunique() > 1).sum()) == 0
    assert float((grp_inv["D_obs"].max() - grp_inv["D_obs"].min()).max()) == 0.0
    assert float((grp_inv["D_true"].max() - grp_inv["D_true"].min()).max()) == 0.0

    tol = 1e-8
    assert (m3p.L_dual <= m3p.L_primal + tol).all()
    assert (m3p.L_primal <= m3p.U_primal + tol).all()
    assert (m3p.U_primal <= m3p.U_dual + tol).all()
    assert int((m3p.status == STATUS_UNDECIDED).sum()) == 0
    assert (m3s.mean_primal_width_pt <= m3s.mean_width_pt + tol).all()

    # Exact 6-way status partition and NaN conditional false-cert rate when n_cert == 0
    st6 = ["cert_mixed_pt", "cert_seg_pt", "strict_opposite_ni_pt", "zero_touch_one_sided_pt", "pinned_zero_pt", "undecided_pt"]
    assert (m3s[st6].sum(axis=1) == m3s["n_patients"]).all()
    zcert = m3s[m3s["cert_rate_pt"] == 0]
    assert zcert["false_cert_rate_cond"].isna().all()
    assert zcert["false_cert_rate_given_cert_pt"].isna().all()

    # Verify pooled CSV rows (both patient_pooled & total_error_pooled) have zero stale -0.5 clamps
    meta = pd.DataFrame(
        [{"study": g.study, "patient": g.patient, "core": g.core, "field": g.field, "hmax": float(g.hmix_table.max())} for g in all_graphs]
    )
    meta["a_pw"] = patient_weights(meta, "patient", "core")
    lmin_map = (meta["a_pw"] * (-meta["hmax"])).groupby([meta["study"], meta["patient"]]).sum().to_dict()
    pp = m3p[m3p.budget_mode.isin(["patient_pooled", "total_error_pooled"])].copy()
    pp["l_min_exact"] = [lmin_map[(s, p)] for s, p in zip(pp["study"], pp["patient"])]
    assert (pp.L_dual >= pp.l_min_exact - tol).all()
    at_m05 = pp[np.abs(pp.L_dual + 0.5) < 1e-9]
    assert ((np.abs(at_m05.L_primal + 0.5) < 1e-7) | (np.abs(at_m05.l_min_exact + 0.5) < 1e-7)).all()

    in_set = m3p[m3p.true_in_set == 1]
    assert ((in_set.L_dual - 1e-6 <= in_set.D_true) & (in_set.D_true <= in_set.U_dual + 1e-6)).all()
    assert (in_set.false_cert == 0).all()

    for _, g in m3p.groupby(["study", "model", "rule", "budget_mode", "patient"]):
        by_t = g.set_index("tier")
        pairs = [("L0_joint", "L0_solo"), ("L0_joint", "L1_joint")]
        if "L2_joint" in by_t.index:
            pairs.append(("L1_joint", "L2_joint"))
        for par, ch in pairs:
            if par in by_t.index and ch in by_t.index:
                assert by_t.at[ch, "width"] <= by_t.at[par, "width"] + 1e-7
                assert by_t.at[ch, "L_dual"] >= by_t.at[par, "L_dual"] - 1e-7
                assert by_t.at[ch, "U_dual"] <= by_t.at[par, "U_dual"] + 1e-7
    for _, g in m3s.groupby(["study", "model", "rule", "budget_mode"]):
        by_t = g.set_index("tier")
        for wcol in ("mean_width_pt", "mean_primal_width_pt"):
            for par, ch in [("L0_joint", "L0_solo"), ("L0_joint", "L1_joint"), ("L1_joint", "L2_joint")]:
                if par in by_t.index and ch in by_t.index:
                    assert by_t.at[ch, wcol] <= by_t.at[par, wcol] + 1e-7


def test_m3_patient_pooled_lower_bound_soundness(all_graphs: list[FieldGraph]) -> None:
    """Verify solve_patient_pooled_bounds never clamps L_dual above L_primal or true min D < -0.5 on small n."""
    g = next(x for x in all_graphs if x.study == "Orion" and x.field == "0a1d722dc625")  # n=6, min D = -0.6
    r = solve_patient_pooled_bounds([g], np.array([1.0]), [g.y_true], [np.ones(g.n)], B_FP_p=g.n, B_FN_p=g.n, need_tight=False)
    assert r["L_dual"] <= r["L_primal"] + 1e-9, (
        f"BUG in certify.py: solve_patient_pooled_bounds clamps L_dual={r['L_dual']:.4f} > "
        f"L_primal={r['L_primal']:.4f} (true min D=-0.6000 on n=6 field because H_mix(n/2)=n/(2(n-1)) > 0.5)."
    )


def test_m3_accuracy_tiers_when_complete() -> None:
    """Verify M3 v2 576-row m3_accuracy_tiers.csv (5 modes x 4 tiers x 2 structures): 6-way partition, distinct cohort acc & nesting."""
    tp = RES / "m3_accuracy_tiers.csv"
    assert tp.exists(), "m3_accuracy_tiers.csv not found"
    mt = pd.read_csv(tp)
    assert len(mt) == 576
    assert {"mean_primal_width_pt", "primal_width_red_vs_L0j", "primal_width_red_vs_L0s"}.issubset(mt.columns)
    assert sorted(mt.target_acc.unique().tolist()) == [0.85, 0.90, 0.95, 0.98]
    assert sorted(mt.error_structure.unique().tolist()) == ["iid", "spatial_corr"]
    assert sorted(mt.budget_mode.unique().tolist()) == [
        "patient_pooled", "size_aware", "total_error_pooled", "total_error_window", "worst_window"
    ]

    # Exact 6-way status partition, 0 undecided, NaN conditional false-cert when n_cert == 0
    st6 = ["cert_mixed_pt", "cert_seg_pt", "strict_opposite_ni_pt", "zero_touch_one_sided_pt", "pinned_zero_pt", "undecided_pt"]
    assert (mt[st6].sum(axis=1) == mt["n_patients"]).all()
    assert int(mt["undecided_pt"].sum()) == 0
    zcert = mt[mt["cert_rate_pt"] == 0]
    assert zcert["false_cert_rate_cond"].isna().all()
    assert zcert["false_cert_rate_given_cert_pt"].isna().all()
    assert (mt["mean_primal_width_pt"] <= mt["mean_width_pt"] + 1e-8).all()
    assert (mt["cov_interval_pt"] >= mt["cov_set_pt"] - 1e-12).all()
    assert (mt["false_cert_rate_all_pt"] <= 0.05 + 1e-12).all()

    # Distinct true per-cohort cell_acc across all 144 (model, budget_mode, tier) groups
    for _, grp in mt.groupby(["model", "budget_mode", "tier"]):
        all_acc = grp.loc[grp.study == "All_112pts", "cell_acc"].iloc[0]
        assert not np.allclose(grp[grp.study != "All_112pts"]["cell_acc"].to_numpy(), all_acc, atol=1e-9)

    # Strict nesting on BOTH dual and primal widths across all (model, study, budget_mode) groups
    for _, g in mt.groupby(["model", "study", "budget_mode"]):
        by_t = g.set_index("tier")
        for wcol in ("mean_width_pt", "mean_primal_width_pt"):
            assert by_t.at["L0_solo", wcol] <= by_t.at["L0_joint", wcol] + 1e-7
            assert by_t.at["L1_joint", wcol] <= by_t.at["L0_joint", wcol] + 1e-7
            if "L2_joint" in by_t.index:
                assert by_t.at["L2_joint", wcol] <= by_t.at["L1_joint", wcol] + 1e-7

    # Closed dual/primal gap at 98% iid window L1_joint (< 1.15x) & positive certification power
    sub98 = mt[(mt.study == "All_112pts") & (mt.model == "sim_98_iid") & (mt.tier == "L1_joint")]
    assert len(sub98) == 5 and (sub98["cert_rate_pt"] > 0.03).all()
    assert sub98.loc[sub98.budget_mode == "total_error_pooled", "cert_rate_pt"].iloc[0] > 0.14
    win98 = sub98[sub98.budget_mode.isin(["worst_window", "size_aware", "total_error_window"])]
    assert ((win98["mean_width_pt"] / win98["mean_primal_width_pt"]) < 1.15).all()


def test_m3_v2_paired_delta_30_draws() -> None:
    """Audit all 930 rows (900 draw + 30 summary) of m3_paired_delta.csv and independently recompute delta_C & p_sign."""
    from scipy.stats import binomtest

    mpd = pd.read_csv(RES / "m3_paired_delta.csv")
    draws = mpd[mpd["row_type"] == "draw"]
    summ = mpd[mpd["row_type"] == "summary"]
    assert len(mpd) == 930 and len(draws) == 900 and len(summ) == 30
    assert (draws["cov_interval_iid"] >= draws["cov_set_iid"] - 1e-12).all()
    assert (draws["cov_interval_spatial"] >= draws["cov_set_spatial"] - 1e-12).all()
    assert (draws["W_primal_iid"] <= draws["W_dual_iid"] + 1e-7).all()
    assert (draws["W_primal_spatial"] <= draws["W_dual_spatial"] + 1e-7).all()

    for r in summ.itertuples(index=False):
        sub = draws[(draws.target_acc == r.target_acc) & (draws.budget_mode == r.budget_mode) & (draws.tier == r.tier)]
        assert len(sub) == 30
        dc = (sub["C_spatial"] - sub["C_iid"]).to_numpy()
        dw_d = (sub["W_dual_spatial"] - sub["W_dual_iid"]).to_numpy()
        dw_p = (sub["W_primal_spatial"] - sub["W_primal_iid"]).to_numpy()
        n_neg, n_pos, n_zer = int((dc < -1e-12).sum()), int((dc > 1e-12).sum()), int((np.abs(dc) <= 1e-12).sum())
        p_s = float(binomtest(min(n_neg, n_pos), n_neg + n_pos, 0.5).pvalue) if (n_neg + n_pos) > 0 else 1.0
        assert abs(dc.mean() - r.delta_C_mean) < 1e-10
        assert abs(np.median(dc) - r.delta_C_median) < 1e-10
        assert abs(p_s - r.delta_C_sign_p) < 1e-10
        assert (n_neg, n_pos, n_zer) == (r.delta_C_n_neg, r.delta_C_n_pos, r.delta_C_n_zero)
        assert abs(dw_d.mean() - r.delta_W_dual_mean) < 1e-10
        assert abs(dw_p.mean() - r.delta_W_primal_mean) < 1e-10

    # Verify headline regime split at 98% L1_joint: 3 window modes strongly collapse vs total_error_pooled resilient
    s98 = summ[(summ.target_acc == 0.98) & (summ.tier == "L1_joint")].set_index("budget_mode")
    for wmode in ("total_error_window", "worst_window", "size_aware"):
        assert s98.at[wmode, "delta_C_mean"] < -0.05 and s98.at[wmode, "delta_C_sign_p"] < 1e-5
    d98_tp = draws[(draws.target_acc == 0.98) & (draws.tier == "L1_joint") & (draws.budget_mode == "total_error_pooled")]
    assert d98_tp["C_iid"].mean() > 0.17 and d98_tp["C_spatial"].mean() > 0.16
    s95_p = summ[(summ.target_acc == 0.95) & (summ.tier == "L1_joint") & (summ.budget_mode == "total_error_pooled")].iloc[0]
    assert s95_p.delta_C_mean < -0.02 and s95_p.delta_C_sign_p < 1e-4


# ---------------------------------------------------------------------------
# 4. M4 Stability Corollary, Morphotype Control & Spatial Error Autocorrelation
# ---------------------------------------------------------------------------

def test_m4_k0_bug_fix_and_persistence() -> None:
    """Verify k=0 self-match bug is 100% removed and matches R38 trajectories algebraically to 1e-12."""
    _require_inputs(R38_RES / "phase_trajectory.csv", R38_RES / "cycle_trajectory.csv")
    m4s = pd.read_csv(RES / "m4_stability_corollary.csv")
    for src, K in (("phase", 11), ("cycle", 9)):
        r38_t = pd.read_csv(R38_RES / f"{src}_trajectory.csv")
        for s in ("Orion", "Schurch", "Haist"):
            r38_val = r38_t[(r38_t.study == s) & (r38_t.subset == "all") & (r38_t.metric == "repeatability")]["mean"].iloc[0]
            sub = m4s[(m4s.source == src) & (m4s.model == "vm_CD3") & (m4s.study == s) & (m4s.subset == "all")].set_index("metric")
            m4_bug = sub.at["repeatability_with_k0_bug", "mean"]
            m4_fix = sub.at["repeatability_non_origin", "mean"]
            m4_del = sub.at["repeatability_k0_bug_delta", "mean"]
            assert abs(r38_val - m4_bug) < 1e-12
            assert abs((K * m4_bug - 1.0) / (K - 1) - m4_fix) < 1e-12
            assert abs((m4_bug - m4_fix) - m4_del) < 1e-12
            assert m4_del > 0.0


def test_m4_morphotype_nk_control() -> None:
    """Independently verify Haist C=NK (n=55, 649 triplets, T>NK=0.5507, T>B=0.5563, gap=-0.0056)."""
    _require_inputs(R37_RES / "triplet_measures.csv.gz", R37_RES / "triplet_classes.csv.gz")
    m4m = pd.read_csv(RES / "m4_mechanistic_morphotype.csv")
    tm = pd.read_csv(R37_RES / "triplet_measures.csv.gz")
    tc = pd.read_csv(R37_RES / "triplet_classes.csv.gz")
    h = tm[tm.study == "Haist"].merge(
        tc[(tc.study == "Haist") & (tc.role == "C")][["window", "id", "cell_class"]].drop_duplicates(),
        left_on=["window", "c"], right_on=["window", "id"], validate="many_to_one",
    )
    nk = h[h.cell_class == "NK"].copy()
    for col, a, b in (("TB", "T_vm_CD3", "B_vm_CD3"), ("TC", "T_vm_CD3", "C_vm_CD3"), ("BC", "B_vm_CD3", "C_vm_CD3")):
        nk[col] = 0.5 + 0.5 * np.sign(nk[a] - nk[b])
    nk["gap"] = nk["TC"] - nk["TB"]
    p_nk = nk.groupby(["pid", "specimen", "window", "quad", "t", "b"])[["TB", "TC", "BC", "gap"]].mean()
    for lv in (4, 3, 2, 1):
        p_nk = p_nk.groupby(level=list(range(lv))).mean()

    row_nk = m4m[(m4m.comparator_group == "NK") & (m4m.marker == "vm_CD3")].iloc[0]
    assert len(nk) == int(row_nk.triplets) == 649
    assert len(p_nk) == int(row_nk.patients) == 55
    assert abs(p_nk.TB.mean() - row_nk.TB) < 1e-12
    assert abs(p_nk.TC.mean() - row_nk.TC) < 1e-12
    assert abs(p_nk.gap.mean() - row_nk.gap) < 1e-12


def test_m4_spatial_error_decomposition_and_ensemble() -> None:
    """Verify exact excess == single + dyadic (<1e-10) & R38 parity + M4 ensemble 0 undecided."""
    _require_inputs(R38_RES / "legacy_exchange.csv")
    m4c = pd.read_csv(RES / "m4_spatial_error_corr.csv")
    assert np.allclose(
        m4c["excess_heterotypic"].to_numpy(),
        (m4c["single_node_term"] + m4c["dyadic_error_term"]).to_numpy(),
        atol=1e-10,
    )
    lx = pd.read_csv(R38_RES / "legacy_exchange.csv")
    for s in ("Orion", "Schurch", "Haist"):
        r38_ex = lx[(lx.study == s) & (lx.subset == "all") & (lx.metric == "excess")]["mean"].iloc[0]
        m4_ex = m4c[(m4c.study == s) & (m4c.model == "vm_CD3")]["excess_heterotypic"].iloc[0]
        assert abs(r38_ex - m4_ex) < 1e-12

    m4e = pd.read_csv(RES / "m4_ensemble_certification.csv")
    base_e = m4e[m4e.method.isin(["single", "adjacent", "spread"])]
    assert (base_e["n_undecided"] == 0).all()
    vm_e = base_e[(base_e.model == "vm_CD3") & (base_e.threshold_mode == "oracle_k")]
    assert np.allclose(vm_e["errors_ge_r_star"].to_numpy(), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. M5 Multi-Graph Non-Oracle Audit & mSIGHT F_{T->B} Exact MILP
# ---------------------------------------------------------------------------

def test_m5_geary_newman_and_zero_leakage() -> None:
    """Independently verify textbook Geary's C, Newman r, d==0 check, and zero test-label leakage in M5."""
    _require_inputs(*CELLS, *ADJACENCY)
    from dataclasses import replace
    from scipy.spatial.distance import pdist, squareform
    from certify_then_recover import multigraph_msight as m5

    graphs = m5.load_graphs()
    # Zero coincident cell pairs across all 686 fields
    for g in graphs[m5.ANNULUS]:
        d = squareform(pdist(g.xy))
        assert int(np.triu(d == 0, 1).sum()) == 0

    # Textbook Geary's C & Newman mixing-matrix r across all 3 graphs
    rng = np.random.default_rng(202612161)
    for gname in (m5.ANNULUS, m5.CLINICAL, m5.KNN):
        for idx in rng.choice(686, size=15, replace=False):
            g = graphs[gname][int(idx)]
            y = g.y_true.astype(float)
            W = 2.0 * g.m
            C_ind = ((g.n - 1.0) / (2.0 * W)) * (2.0 * float(np.sum((y[g.edges_u] - y[g.edges_v]) ** 2))) / float(np.sum((y - y.mean()) ** 2))
            yu, yv = g.y_true[g.edges_u], g.y_true[g.edges_v]
            E = np.array([
                [float(np.sum((yu == 0) & (yv == 0))) / g.m, float(np.sum(yu != yv)) / (2.0 * g.m)],
                [float(np.sum(yu != yv)) / (2.0 * g.m), float(np.sum((yu == 1) & (yv == 1))) / g.m],
            ])
            e2 = float(np.sum(E @ E))
            r_ind = (np.trace(E) - e2) / (1.0 - e2) if (1.0 - e2) > 1e-12 else np.nan
            res = m5.mixing(g, g.y_true)
            assert abs(res["C_geary"] - C_ind) < 1e-13
            assert abs(res["D"] - res["H_mix"] * (C_ind - 1.0)) < 1e-13
            if np.isfinite(r_ind):
                assert abs(res["r"] - r_ind) < 1e-13

    # Active test-label inversion across all 5 folds x 686 fields x 5 non-oracle predictors
    base = graphs[m5.CLINICAL]
    folds0, preds0 = m5.predict(base)
    for f in range(5):
        corrupt = [replace(g, y_true=(1 - g.y_true).astype(np.int8)) if folds0[i] == f else g for i, g in enumerate(base)]
        folds1, preds1 = m5.predict(corrupt)
        np.testing.assert_array_equal(folds0, folds1)
        for i in np.flatnonzero(folds0 == f):
            for key in m5.NONORACLE:
                np.testing.assert_array_equal(preds0[int(i)][key], preds1[int(i)][key])


def test_m5_msight_independent_bruteforce_and_dp() -> None:
    """Independent brute-force verification of mSIGHT hypergeometric null, MILP bounds & _contact_floor DP."""
    _require_inputs(*CELLS, *ADJACENCY)
    from certify_then_recover import multigraph_msight as m5

    graphs = m5.load_graphs()
    _, preds = m5.verified_predictions(graphs)
    small_ids = [i for i, g in enumerate(graphs[m5.CLINICAL]) if g.n <= 12]
    rng = np.random.default_rng(202612162)
    pick = rng.choice(small_ids, size=10, replace=False)

    for gname in (m5.CLINICAL, m5.ANNULUS):
        for i in pick:
            g = graphs[gname][int(i)]
            n = g.n
            Y = np.empty((1 << n, n), dtype=np.int8)
            for bit in range(n):
                Y[:, bit] = (np.arange(1 << n, dtype=np.int32) >> bit) & 1
            K = Y.sum(axis=1)
            nbs: list[list[int]] = [[] for _ in range(n)]
            for u, v in zip(g.edges_u.tolist(), g.edges_v.tolist()):
                nbs[u].append(v); nbs[v].append(u)
            hits = np.zeros(1 << n, dtype=np.int32)
            for node in range(n):
                if nbs[node]:
                    hits += ((Y[:, node] == 1) & (Y[:, nbs[node]] == 0).any(axis=1)).astype(np.int32)
            F = np.where((K > 0) & (K < n), hits / np.maximum(K, 1), 0.0)
            mu_enum = np.zeros(n + 1)
            for k in range(1, n):
                mu_enum[k] = float(F[K == k].mean())
                assert abs(mu_enum[k] - m5.mu_ftb(g, k)) < 1e-13
            D_enum = F - mu_enum[K]

            for model, rule, exact in [("vm_CD3", "top_k", True), ("vm_CD3", "youden_z", False), ("actual_T", "youden_raw", False)]:
                z = preds[int(i)][model, rule]
                fp, fn = m5.errors(z, g.y_true)
                y_fp = ((z == 1) & (Y == 0)).sum(axis=1)
                y_fn = ((z == 0) & (Y == 1)).sum(axis=1)
                ok = ((y_fp == fp) & (y_fn == fn)) if exact else ((y_fp <= fp) & (y_fn <= fn))
                lo_e, hi_e = float(D_enum[ok].min()), float(D_enum[ok].max())
                r = m5.solve_msight_bounds(g, z, fp, fn, exact_counts=exact, time_limit=5.0)
                assert abs(r.L_dual - lo_e) < 1e-12 and abs(r.L_primal - lo_e) < 1e-12
                assert abs(r.U_primal - hi_e) < 1e-12 and abs(r.U_dual - hi_e) < 1e-12
                # Verify _contact_floor bitset DP cut soundness (bypassing n <= 14 guard)
                closed = m5._closed(g)
                kh = int(z.sum())
                high = (kh - fp + fn) if exact else (kh + fn)
                need = closed @ (1 - z)
                min_size = np.maximum(kh - fp + need, g.degree + 1)
                possible = (need <= fn) & (min_size <= high)
                neg = int.from_bytes(np.packbits(1 - z), "little")
                unions = {0: 0}
                for packed in np.packbits(closed[possible], axis=1):
                    mask = int.from_bytes(packed, "little")
                    upd = unions.copy()
                    for pr, cnt in unions.items():
                        req = pr | mask
                        if (req & neg).bit_count() <= fn and req.bit_count() <= high:
                            upd[req] = max(upd.get(req, 0), cnt + 1)
                    unions = upd
                mx = np.zeros(n + 1, dtype=int)
                for req, cnt in unions.items():
                    fst = max(req.bit_count(), (kh - fp) + (req & neg).bit_count())
                    if fst <= high:
                        mx[fst] = max(mx[fst], cnt)
                floor_dp = np.arange(n + 1) - np.maximum.accumulate(mx)
                ok_idx = np.flatnonzero(ok & (K > 0) & (K < n))
                assert (hits[ok_idx] >= floor_dp[K[ok_idx]]).all()


def test_m5_csv_invariants_and_headlines() -> None:
    """Audit all 17,150 M5 MILP rows, 980 brute-force checks, cross-graph parity & headline numbers."""
    mf = pd.read_csv(RES / "m5_multigraph_fields.csv.gz")
    ms = pd.read_csv(RES / "m5_multigraph_nonoracle.csv")
    bf = pd.read_csv(RES / "m5_msight_ftb_bounds.csv.gz")
    bs = pd.read_csv(RES / "m5_msight_summary.csv")
    br = pd.read_csv(RES / "m5_msight_bruteforce.csv")
    assert len(mf) == 10290 and len(ms) == 60 and len(bf) == 6860 and len(bs) == 40 and len(br) == 980
    assert float(br.max_err.max()) < 1e-12
    assert float(mf.geary_max_err.max()) < 1e-12

    for df, tcol in ((mf, "D_true"), (bf, "Delta_true")):
        assert int((df.status == "undecided").sum()) == 0
        assert (df.L_dual <= df.L_primal + 1e-8).all()
        assert (df.L_primal <= df.U_primal + 1e-8).all()
        assert (df.U_primal <= df.U_dual + 1e-8).all()
        assert ((df.L_dual - 1e-6 <= df[tcol]) & (df[tcol] <= df.U_dual + 1e-6)).all()

    # Cross-graph prediction identity (zero drift across annulus_8_20, clinical_0_20, sym_6nn)
    for _, grp in mf.groupby(["model", "rule"]):
        piv = grp.pivot(index=["study", "field"], columns="graph", values=["k_hat", "fp", "fn"])
        for col in ("k_hat", "fp", "fn"):
            assert (piv[col]["annulus_8_20"] == piv[col]["clinical_0_20"]).all()
            assert (piv[col]["annulus_8_20"] == piv[col]["sym_6nn"]).all()

    # Headline numbers
    vm_c = ms[(ms.study == "All_112pts") & (ms.graph == "clinical_0_20") & (ms.model == "vm_CD3") & (ms.rule == "youden_z")].iloc[0]
    assert int(vm_c.n_strict_opposite_ni) == 684 and int(vm_c.n_ni_any) == 685 and vm_c.p_holm_delta_D < 0.01
    act_c = ms[(ms.study == "All_112pts") & (ms.graph == "clinical_0_20") & (ms.model == "actual_T") & (ms.rule == "youden_raw")].iloc[0]
    assert int(act_c.n_cert) == 94
    ms_vm = bs[(bs.study == "All_112pts") & (bs.graph == "clinical_0_20") & (bs.model == "vm_CD3") & (bs.rule == "top_k") & (bs.exact_counts == True)].iloc[0]
    assert int(ms_vm.n_strict_opposite_ni) == 664 and int(ms_vm.n_ni_any) == 677 and ms_vm.p_holm_delta_Delta < 0.01
    ms_act = bs[(bs.study == "All_112pts") & (bs.graph == "clinical_0_20") & (bs.model == "actual_T") & (bs.rule == "youden_raw")].iloc[0]
    assert int(ms_act.n_cert) == 96


# ---------------------------------------------------------------------------
# 6. M6 Active Cell-Audit (U_S) & Niche Epithelial-vs-T Cohort (Part B)
# ---------------------------------------------------------------------------

def test_m6_fixed_bounds_independent_bruteforce_and_leakage(all_graphs: list[FieldGraph]) -> None:
    """Independent brute-force check of solve_bounds_fixed, _outer, monotonicity, mismatch & zero y_true leakage."""
    _require_inputs(NICHE / "cores.csv", NICHE / "cells.csv.gz")
    from dataclasses import replace
    from certify_then_recover import active_audit as m6

    small = [g for g in all_graphs if 8 <= g.n <= 12 and 2 <= g.y_true.sum() <= g.n - 2]
    rng = np.random.default_rng(202612163)
    for idx in rng.choice(len(small), size=10, replace=False):
        g = small[int(idx)]
        Y, _, D, _ = _independent_enumerate(g)
        y = g.y_true
        z = y.copy()
        flip_i = rng.choice(g.n, size=min(3, g.n // 3), replace=False)
        z[flip_i] ^= 1
        fp, fn = m6._counts(z, y)
        y_fp = ((z == 1) & (Y == 0)).sum(axis=1)
        y_fn = ((z == 0) & (Y == 1)).sum(axis=1)
        order = rng.permutation(g.n)
        for exact in (True, False):
            btot = None if exact else (fp + fn)
            bfp, bfn = (fp, fn) if exact else (fp + fn, fp + fn)
            ok_all = ((y_fp == fp) & (y_fn == fn)) if exact else ((y_fp <= bfp) & (y_fn <= bfn) & ((y_fp + y_fn) <= btot))
            prev_w = np.inf
            for frac in (0.0, 0.2, 0.5):
                mask = np.zeros(g.n, bool)
                mask[order[:int(np.floor(frac * g.n + 0.5))]] = True
                ok = ok_all & (Y[:, mask] == y[mask]).all(axis=1)
                lo_e, hi_e = float(D[ok].min()), float(D[ok].max())
                for fm in (True, False):
                    res = m6.solve_bounds_fixed(g, z, bfp, bfn, fixed_mask=mask, y_fixed=y[mask], exact_counts=exact, b_total=btot, force_milp=fm)
                    assert abs(res.L_dual - lo_e) < 1e-11 and abs(res.L_primal - lo_e) < 1e-11
                    assert abs(res.U_primal - hi_e) < 1e-11 and abs(res.U_dual - hi_e) < 1e-11
                assert res.W_dual <= prev_w + 1e-9
                prev_w = res.W_dual
        # Budget mismatch check when revealed errors exceed budget
        for cell_i in flip_i:
            mask = np.zeros(g.n, bool)
            mask[cell_i] = True
            bfp_m = 0 if (z[cell_i] == 1 and y[cell_i] == 0) else fp
            bfn_m = 0 if (z[cell_i] == 0 and y[cell_i] == 1) else fn
            rm = m6.solve_bounds_fixed(g, z, bfp_m, bfn_m, fixed_mask=mask, y_fixed=y[mask], exact_counts=False)
            assert rm.infeasible and rm.status == m6.MISMATCH

    # Active test-label inversion leakage test across all 4 ranking strategies (Orion + Niche)
    primary_niche, _ = m6.load_niche()
    for glist, reg in [([g for g in all_graphs if g.study == "Orion"], "actual_T"),
                       ([g for g in all_graphs if g.study == "Orion"], "vm_CD3"),
                       (primary_niche, "sim_95_iid")]:
        sc = {g.field: m6.scores_for(g, reg) for g in glist}
        for sp in m6.patient_splits(glist):
            test_p = sp[3]
            inv_g = [replace(g, y_true=(1 - g.y_true).astype(np.int8)) if g.patient in test_p else g for g in glist]
            p0 = m6.predict_fold(glist, sc, sp)
            p1 = m6.predict_fold(inv_g, sc, sp)
            for g, h in zip(glist, inv_g):
                if g.patient not in test_p:
                    continue
                o0, o1 = m6._orders(g, p0[g.field], reg), m6._orders(h, p1[g.field], reg)
                assert o0.keys() == o1.keys()
                for k in o0:
                    np.testing.assert_array_equal(o0[k], o1[k])


def test_m6_part_b_niche_csv_invariants() -> None:
    """Audit M6 Part B Niche CSVs: core-equal descriptive unit, exact radii, soundness & curve monotonicity."""
    bc = pd.read_csv(RES / "m6_bruteforce_checks.csv")
    nf = pd.read_csv(RES / "m6_niche_fields.csv.gz")
    nc = pd.read_csv(RES / "m6_niche_audit_cores.csv.gz")
    ns = pd.read_csv(RES / "m6_niche_epit_vs_t.csv")

    assert len(bc) == 280 and bool(bc.passed.all()) and float(bc.max_abs_error.max()) < 1e-12
    assert len(nf) == 560 and nf.core.nunique() == 20
    assert nf.unit.unique().tolist() == ["core (n=20, descriptive)"]
    assert ns.unit.unique().tolist() == ["core (n=20, descriptive)"]
    assert int(nf.r_zero_exact.sum()) == 560 and int(nf.r_band05_exact.sum()) == 560
    assert float((nf.D_true - nf.H_mix * (nf.geary_C - 1.0)).abs().max()) < 1e-12

    # Core-level audit soundness & strict dual/primal monotonicity along reveal curves
    ok_nc = nc[nc.status != "infeasible_budget_mismatch"]
    assert (ok_nc.L_dual <= ok_nc.L_primal + 1e-8).all()
    assert (ok_nc.L_primal <= ok_nc.U_primal + 1e-8).all()
    assert (ok_nc.U_primal <= ok_nc.U_dual + 1e-8).all()
    cov_nc = nc[nc.covered == True]
    assert int((cov_nc.status == "infeasible_budget_mismatch").sum()) == 0
    assert bool(cov_nc.interval_hit.all()) and int(cov_nc.false_cert.sum()) == 0
    for _, grp in nc.sort_values("reveal_frac").groupby(["regime", "budget_mode", "patient", "strategy", "random_seed_index"]):
        assert not np.any(np.diff(grp["W_dual"].to_numpy()) > 1e-6)
        assert not np.any(np.diff(grp["W_primal"].to_numpy()) > 1e-6)

    # Biological segregation & phase-transition checks
    bio0 = ns[(ns.section == "biology") & (ns.graph == "0-20um") & (ns.site == "overall")].iloc[0]
    assert bio0.D_true < -0.14 and bio0.frac_segregated > 0.85
    ph0 = ns[(ns.section == "phase_transition") & (ns.graph == "0-20um") & (ns.target == "r_zero")]
    assert (ph0["n_undecided"] == 0).all()
    assert ph0.loc[ph0.accuracy_pct == 95, "cert_lb"].iloc[0] > 0.55
    # Active audit graph_risk width advantage over random on sim_95_iid at 20% reveal
    aa = ns[(ns.section == "active_audit") & (ns.regime == "sim_95_iid") & (ns.budget_mode == "exact_fpfns") & (ns.reveal_frac == 0.2) & (ns.strategy == "graph_risk_minus_random")].iloc[0]
    assert aa.delta_W_dual < -0.05 and aa.p_holm_W_dual < 1e-4


def test_m6_part_a_active_audit_invariants() -> None:
    """Audit M6 Part A (54,258 patient/run rows + 1,554 summaries): monotonicity, soundness, zero-cal-blowup & headlines."""
    ap = pd.read_csv(RES / "m6_active_audit_patients.csv.gz")
    asum = pd.read_csv(RES / "m6_active_audit.csv")
    assert len(ap) == 54258 and len(asum) == 1554
    assert int(ap.full_budget_small_cal.sum()) == 0 and int(ap.n_cal.min()) >= 9

    ok = ap[ap.status != "infeasible_budget_mismatch"]
    assert (ok.L_dual <= ok.L_primal + 1e-8).all()
    assert (ok.L_primal <= ok.U_primal + 1e-8).all()
    assert (ok.U_primal <= ok.U_dual + 1e-8).all()

    cov = ap[ap.covered == True]
    assert int((cov.status == "infeasible_budget_mismatch").sum()) == 0
    assert bool(cov.interval_hit.all()) and int(cov.false_cert.sum()) == 0

    # Strict dual/primal width monotonicity and mismatch irreversibility along every reveal curve
    for _, grp in ap.sort_values("reveal_frac").groupby(
        ["study", "regime", "budget_mode", "patient", "strategy", "random_seed_index"]
    ):
        wd = grp["W_dual"].to_numpy()
        wp = grp["W_primal"].to_numpy()
        assert not np.any(np.diff(wd) > 1e-6)
        assert not np.any(np.diff(wp) > 1e-6)
        assert not np.any(np.diff(np.isnan(wd).astype(int)) < 0)

    # 7-state partition sum == n_units across all non-contrast summary rows
    base_s = asum[~asum.strategy.str.startswith("graph_risk_minus_")]
    st_cols = [
        "n_certified_mixed", "n_certified_segregated", "n_pinned_zero",
        "n_strict_opposite_ni", "n_zero_touch_one_sided", "n_undecided", "n_infeasible_mismatch",
    ]
    assert (np.abs(base_s[st_cols].sum(axis=1) - base_s["n_units"]) <= 1e-7).all()

    # Key Part A headlines: Orion actual_T conformal unlock + 95% tier paired width/cert gains
    ori30 = asum[
        (asum.study == "Orion") & (asum.regime == "actual_T") & (asum.budget_mode == "conformal_total")
        & (asum.reveal_frac == 0.3) & (asum.strategy == "graph_risk")
    ].iloc[0]
    assert abs(ori30.cert_rate_pt - 2.0 / 21.0) < 1e-9 and ori30.false_cert_count == 0.0
    ori30_c = asum[
        (asum.study == "Orion") & (asum.regime == "actual_T") & (asum.budget_mode == "conformal_total")
        & (asum.reveal_frac == 0.3) & (asum.strategy == "graph_risk_minus_random")
    ].iloc[0]
    assert ori30_c.delta_W_dual < -0.06 and ori30_c.p_holm_W_dual < 1e-4

    p95 = asum[
        (asum.study == "Pooled") & (asum.regime == "sim_95_iid") & (asum.budget_mode == "exact_fpfns")
        & (asum.reveal_frac == 0.2) & (asum.strategy == "graph_risk_minus_random")
    ].iloc[0]
    assert p95.delta_cert_rate > 0.35 and p95.p_holm_cert_rate < 1e-10 and p95.p_holm_W_dual < 1e-20


# ---------------------------------------------------------------------------
# 7. M7 Design-Based Spatial Recovery (Graph-PPI + Non-Asymptotic E-Value CIs)
# ---------------------------------------------------------------------------

def test_m7_independent_pair_rep_support_and_node_tile_ht(all_graphs: list[FieldGraph]) -> None:
    """Independently verify pair-sum D(y), support bounds (incl. isolated nodes), and exact 2^n node/tile HT moments."""
    import itertools
    from types import SimpleNamespace
    from certify_then_recover import multigraph_msight as m5
    from certify_then_recover import recover_gppi as m7
    from certify_then_recover import identification as ident

    small_real = [g for g in all_graphs if g.n <= 8][:4]
    iso_xy = np.array([[0, 0], [5, 0], [10, 0], [5, 5], [10, 5], [60, 0], [90, 0]], float)
    iu, iv, _ = ident.build_edges(iso_xy, d_min=0)
    iso_g = SimpleNamespace(
        n=7, m=len(iu), xy=iso_xy, edges_u=iu, edges_v=iv,
        y_true=np.array([1, 0, 1, 0, 1, 0, 1], np.int8),
        degree=np.bincount(np.r_[iu, iv], minlength=7),
    )

    p_test = 0.37
    rho = (1.0 - p_test) / p_test
    for g in small_real + [iso_g]:
        n = g.n
        N = n * (n - 1) // 2
        Y = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int8)
        K = Y.sum(axis=1)
        H = (Y[:, g.edges_u] != Y[:, g.edges_v]).mean(axis=1)
        Hm = np.where((K > 0) & (K < n), 2.0 * K * (n - K) / float(n * (n - 1)), 0.0)
        D_all = H - Hm

        A_adj = np.zeros((n, n), dtype=float)
        A_adj[g.edges_u, g.edges_v] = A_adj[g.edges_v, g.edges_u] = 1.0
        ii, jj = np.triu_indices(n, 1)
        c_ij = A_adj[ii, jj] / float(g.m) - 1.0 / float(N)
        D_pair = (Y[:, ii] != Y[:, jj]).astype(float) @ c_ij
        assert float(np.max(np.abs(D_all - D_pair))) < 1e-13

        lo_d, hi_d = m7.support(g, m7.D)
        assert (D_all >= lo_d - 1e-12).all() and (D_all <= hi_d + 1e-12).all()
        C_all = np.array([m5.delta_ftb(g, y) for y in Y], dtype=float)
        lo_c, hi_c = m7.support(g, m7.CONTACT)
        assert (C_all >= lo_c - 1e-12).all() and (C_all <= hi_c + 1e-12).all()

        # Exact 2^n node HT & 2^B tile HT bias and variance
        y0 = g.y_true
        d0 = float(D_all[np.all(Y == y0, axis=1)][0])
        S_n = np.array(list(itertools.product((False, True), repeat=n)), dtype=bool)
        w_n = np.prod(np.where(S_n, p_test, 1.0 - p_test), axis=1)
        est_n = m7.node_ht(g, y0[:, None], S_n, p_test)[:, 0]
        _, var_nc, _ = m7.node_components(g, y0[:, None])
        assert abs(float(w_n @ est_n) - d0) < 1e-13
        assert abs(float(w_n @ ((est_n - d0) ** 2)) - (rho * var_nc[0, 0] + rho * rho * var_nc[1, 0])) < 1e-13

        td = m7.tile_design(g)
        S_t = np.array(list(itertools.product((False, True), repeat=len(td.sizes))), dtype=bool)
        w_t = np.prod(np.where(S_t, p_test, 1.0 - p_test), axis=1)
        est_t = td.estimate(S_t, p_test)
        tc = td.components()
        assert abs(float(w_t @ est_t) - d0) < 1e-13
        assert abs(float(w_t @ ((est_t - d0) ** 2)) - (rho * tc[0] + rho * rho * tc[1])) < 1e-13


def test_m7_independent_martingale_and_zero_future_leakage() -> None:
    """Independently verify exact E[theta_hat]=theta, E[Vhat]=Var, E[E_mix]=1, cov>=0.95 & zero future-unit leakage."""
    import itertools
    from certify_then_recover import recover_gppi as m7

    a = np.array([0.12, 0.21, 0.18, 0.16, 0.19, 0.14])
    starts = np.array([0, 2, 4])
    p = np.array([0.23, 0.58, 1.0, 0.31, 0.44, 0.67])
    bounds = np.array([[-0.55, 0.72], [-0.48, 0.65], [-0.52, 0.60], [-0.60, 0.50], [-0.45, 0.80], [-0.50, 0.70]])
    Y = np.array([-0.41, 0.35, -0.18, 0.27, -0.33, 0.42])
    X = np.array([-0.50, -0.20, 0.40, 0.25, -0.10, 0.55])
    theta = float(a @ Y)

    non_c = np.flatnonzero(p < 1.0)
    bits = np.array(list(itertools.product((False, True), repeat=len(non_c))), dtype=bool)
    mass = np.prod(np.where(bits, p[non_c], 1.0 - p[non_c]), axis=1)
    keep = np.ones((len(bits), len(p)), dtype=bool)
    keep[:, non_c] = bits
    rng = np.random.default_rng(202612167)
    yhat_s = rng.normal(size=(len(keep), len(p)))
    z_s = rng.normal(size=(len(keep), len(p)))
    vx_s = np.full(len(p), 0.1)

    for perm in itertools.permutations(range(3)):
        order = np.tile(perm, (len(keep), 1))
        beta = m7.roi_beta(Y, X, a, p, keep, starts, order)
        bn0 = m7.node_beta(yhat_s, z_s, a, vx_s, starts, order)
        # Active current+future-unit corruption must leave beta_t bit-for-bit invariant!
        for pos, u_k in enumerate(perm):
            sl_k = slice(starts[u_k], starts[u_k + 1] if u_k + 1 < 3 else len(p))
            Y_c = Y.copy()
            yc, zc = yhat_s.copy(), z_s.copy()
            for later_u in perm[pos:]:
                sl = slice(starts[later_u], starts[later_u + 1] if later_u + 1 < 3 else len(p))
                Y_c[sl] = -999.0
                yc[:, sl] = 777.0
                zc[:, sl] = -555.0
            np.testing.assert_array_equal(beta[:, sl_k], m7.roi_beta(Y_c, X, a, p, keep, starts, order)[:, sl_k])
            np.testing.assert_array_equal(bn0[:, sl_k], m7.node_beta(yc, zc, a, vx_s, starts, order)[:, sl_k])

        ctrl = beta * X
        est, vhat = m7.roi_estimate(Y, a, p, keep, ctrl)
        assert abs(float(mass @ est) - theta) < 1e-13
        assert abs(float(mass @ ((est - theta) ** 2 - vhat))) < 1e-13

        ez = m7.e_terms(a, p, Y, bounds, keep, np.zeros_like(ctrl), np.zeros_like(X), m7.PRIMARY)
        ec = m7.e_terms(a, p, Y, bounds, keep, ctrl, X, m7.PRIMARY)
        em = m7.mixture(ez, ec)
        for t_arr, logs in em:
            e_vals = np.exp(logs - t_arr[:, None] * theta).mean(axis=0)
            assert np.all(e_vals > 0) and np.all(np.isfinite(e_vals))
            assert abs(float(e_vals @ mass) - 1.0) < 1e-13
        lo, hi = m7.invert(em, m7.population_bounds(a, p, Y, bounds))
        assert float(mass[(lo <= theta) & (theta <= hi)].sum()) >= 0.95 - 1e-12


def test_m7_csv_invariants_and_all_7_gates() -> None:
    """Independently verify all 5 M7 CSVs, MC-vs-analytic SE parity, and all 7 pre-locked falsification gates."""
    from certify_then_recover import recover_gppi as m7

    dc = pd.read_csv(RES / "m7_design_checks.csv")
    ee = pd.read_csv(RES / "m7_exact_efficiency.csv")
    rc = pd.read_csv(RES / "m7_recovery_coverage.csv")
    dr = pd.read_csv(RES / "m7_directional_recovery.csv")
    pr = pd.read_csv(RES / "m7_patient_recovery.csv.gz")
    assert dc.shape == (54, 6) and ee.shape == (549, 31) and rc.shape == (351, 45)
    assert dr.shape == (99, 18) and pr.shape == (1710, 39)
    assert float(rc["e_empty"].max()) == 0.0 and float(pr["e_empty"].max()) == 0.0

    # MC vs analytic SE parity across all matched pure HT/NODE/TILE rows (excluding NA nonlinear mSIGHT node/tile)
    m_chk = rc[rc.method.isin([m7.HT, m7.NODE, m7.TILE])].merge(
        ee[["dataset", "graph", "estimand", "model", "rule", "f", "method", "se"]],
        on=["dataset", "graph", "estimand", "model", "rule", "f", "method"],
        suffixes=("_mc", "_ana"),
        validate="one_to_one",
    )
    assert len(m_chk) == 180
    na_rows = m_chk[m_chk["se_ana"].isna()]
    assert (na_rows["estimand"] == m7.CONTACT).all() and na_rows["method"].isin([m7.NODE, m7.TILE]).all()
    fin = m_chk[m_chk["se_ana"].notna()]
    assert (np.abs(fin["se_mc"] - fin["se_ana"]) / fin["se_ana"] < 0.03).all()

    # All 7 pre-locked falsification gates
    assert bool(dc.passed.all()) and float(dc.max_abs_error.max()) <= 1e-10 and int(dc.violations.sum()) == 0
    coupled = rc[rc.method.isin([m7.HT, m7.GPPI])]
    real20 = coupled[(coupled.f == 0.20) & (~coupled.model.str.startswith("sim_"))]
    assert (real20.bias_z.abs() <= 4.0).all()
    floor = 0.95 - 3.0 * np.sqrt(0.95 * 0.05 / coupled.n_mc)
    assert (coupled.e_coverage >= floor).all() and float(coupled.e_coverage.min()) >= 0.99
    assert float(pr.e_coverage.min()) == 1.0
    tb20_ht = real20[(real20.dataset == m7.ALL) & (real20.estimand == m7.D) & (real20.method == m7.HT)]
    assert (tb20_ht["mse_eff_vs_node"] >= 5.0).all()
    vm_gppi = coupled[(coupled.model == "vm_CD3") & (coupled.method == m7.GPPI)]
    assert ((1.0 / vm_gppi["mse_eff_vs_roi"]) <= 1.10).all()
    act_best = coupled[(coupled.model == "actual_T") & (coupled.method == m7.GPPI)].groupby(["f", "graph", "estimand"])["var_eff_vs_roi"].max()
    lung95 = coupled[(coupled.model == "sim_95") & (coupled.method == m7.GPPI)]["var_eff_vs_roi"]
    assert (act_best >= 1.25).all() and (lung95 >= 4.0).all()
    dr20 = dr[dr.f == 0.20]
    tb_deb = dr20[(dr20.dataset == m7.ALL) & (dr20.estimand == m7.D) & (dr20.direction == "debias")]
    assert len(tb_deb) == 12 and (tb_deb["e_power"] >= 0.89).all()
    lung_pure = dr20[(dr20.dataset == m7.LUNG) & (dr20.model == "none")]
    assert len(lung_pure) == 1 and float(lung_pure["e_power"].iloc[0]) >= 0.99


# M8–M10. Independent finite laws, perturbations and published-table identities.

def _mask_law(p):
    """All positive-probability masks, including any certainty fields."""
    active = np.flatnonzero(p < 1)
    keep = np.ones((1 << len(active), len(p)), bool)
    keep[:, active] = (np.arange(len(keep))[:, None] >> np.arange(len(active))) & 1
    mass = np.prod(np.where(keep, p, 1-p), axis=1)
    assert abs(math.fsum(mass)-1) < 1e-15
    return keep, mass


def _check_opt_law(y, a, p, bounds, keep, mass, control, alpha):
    """Reconstruct the two conditional factors directly, without using R or K."""
    from certify_then_recover import evalue_sharpening as m9

    tails = m9._new_terms(y, a, p, bounds, keep, control, (m9.OPT,), alpha)[m9.OPT]
    active = p < 1
    q = 1-p[active]
    for slopes, logs, prior in tails:
        e = np.exp(logs-slopes[:, None]*(a@y))
        for t, actual in zip(slopes, e):
            # Move the center towards the safe edge before observing the unit.
            edge = bounds[active, int(t < 0)]
            limit = edge-.9*np.log(q)/(t*a[active])
            center = (np.minimum if t > 0 else np.maximum)(control[:, active], limit)
            absent = np.exp(-t*a[active]*(y[active]-center))
            present = (1-q*absent)/p[active]
            factor = np.where(keep[:, active], present, absent)
            np.testing.assert_allclose(actual, factor.prod(1), rtol=2e-13, atol=1e-14)
        assert np.max(np.abs(e @ mass-1)) < 1e-14
        assert abs(math.fsum((prior @ e)*mass)-1) < 1e-14


def test_m8_signed_ht_predictable_gppi_and_exact_bets():
    import itertools
    from certify_then_recover import downstream_contrasts as m8
    from certify_then_recover import recover_gppi as m7

    w = np.array([.25, -.375, -.375, .25, .5, -.25])
    Y = np.array([.24, -.29, .15, -.05, -.22, .16])
    X = np.array([.18, -.21, -.09, -.14, -.32, .22])
    box = np.column_stack([np.linspace(-.55, -.35, 6), np.linspace(.26, .51, 6)])
    a, values, bounds = m8.reflect(w, np.column_stack([Y, X]), box)
    y, x = values.T
    np.testing.assert_array_equal(a, abs(w))
    np.testing.assert_array_equal(bounds, np.sort(np.sign(w)[:, None]*box, axis=1))
    np.testing.assert_array_equal(values, np.sign(w)[:, None]*np.column_stack([Y, X]))
    starts = np.array([0, 2, 4])
    units = np.repeat(np.arange(3), 2)
    for last in (.625, 1.):
        p = np.array([.25, .5, .375, .875, .75, last])
        keep, mass = _mask_law(p)
        v = w**2*(1-p)/p
        ridge = max(v*X**2)
        for perm in itertools.permutations(range(3)):
            order = np.tile(perm, (len(keep), 1))
            beta = m7.roi_beta(y, x, a, p, keep, starts, order)
            for t, unit in enumerate(perm):
                past = np.isin(units, perm[:t])
                z = keep*(v/p)*past
                ref = np.clip((z @ (X*Y))/(ridge + z @ (X**2)), 0., 1.)
                assert np.max(abs(beta[:, units == unit]-ref[:, None])) < 1e-15
            for coef in (np.zeros_like(beta), beta):
                est, _ = m7.roi_estimate(y, a, p, keep, coef*x)
                direct = (coef*X + keep*(Y-coef*X)/p) @ w
                assert np.max(abs(est-direct)) < 1e-15
                assert abs(math.fsum(mass*est)-w@Y) < 1e-15
                _check_opt_law(y, a, p, bounds, keep, mass, coef*x, .05)


def test_m8_orion_registered_grid_and_fold_references():
    _require_inputs(ROSTER, R38_RES / "Orion_cells.csv.gz",
                    *(R37_RES / f"{name}.csv.gz" for name in
                      ("regions", "virtual_regions", "hipi_regions", "regions128")))
    import hashlib
    from certify_then_recover import downstream_contrasts as m8

    data = m8.region_tables([])
    tiles = data[data.study == "Orion"].drop_duplicates("window").reset_index(drop=True)
    meta, components = m8.crop_components("Orion", tiles)
    assert len(tiles) == 2243 and len(components) == 83
    raw = pd.read_csv(R37_RES / "regions128.csv.gz").query("study == 'Orion'").set_index("window")
    xy = tiles[["x", "y"]].to_numpy()
    np.testing.assert_allclose(xy*.325, raw.loc[tiles.window, ["x_um", "y_um"]], atol=1e-9, rtol=0)
    # Construct edges by exact coordinate lookup, separately for each specimen.
    neighbors = [set() for _ in xy]
    for _, block in tiles.groupby("specimen"):
        ids = {tuple(xy[i]): i for i in block.index}
        assert len(ids) == len(block)
        u, v = np.triu_indices(len(block), 1)
        points = xy[block.index]
        assert (abs(points[u]-points[v]).max(axis=1) >= 512).all()
        for (x, y), i in ids.items():
            for key in ((x+512, y), (x, y+512)):
                if key in ids:
                    neighbors[i].add(ids[key])
                    neighbors[ids[key]].add(i)
    selected = np.concatenate(components)
    assert len(np.unique(selected)) == len(selected) == 1164
    edges = 0
    for ids in components:
        g = m8.tile_graph(tiles.loc[ids], edges, np.zeros(len(ids), np.int8))
        expected = {(i, j) for i in ids for j in neighbors[i] if i < j}
        assert expected == set(zip(ids[g.edges_u], ids[g.edges_v]))
        assert all(neighbors[i].issubset(ids) for i in ids)
        edges += g.m
    assert edges == 1541
    np.testing.assert_allclose([meta["grid_step_um"], meta["measured_square_um"],
                                meta["central_gap_um"]], [166.4, 96.85, 69.55])
    # R37 and R38 hash the same case roster under different study tags.
    cases = pd.read_csv(ROSTER,
                        usecols=["patient"]).patient.unique()
    def tag(study, case):
        return hashlib.sha256(f"marker37/{study}/{case}".encode()).hexdigest()[:12]
    lookup = {tag("Orionpatient", c): tag("Orion", c) for c in cases}
    r38 = pd.read_csv(R38_RES / "Orion_cells.csv.gz", usecols=["patient"]).patient.unique()
    pts = set(tiles.loc[selected].pid)
    assert (len(r38), len(pts), len(pts & {lookup[p] for p in r38})) == (21, 23, 16)

    # Check mid-ranks with ties using explicit comparisons to other folds.
    frame = pd.DataFrame(dict(split=[0, 0, 1, 1, 2], A=[3, 2, 2, 3, 1], B=[1, 2, 1, 2, 3]))
    scores = m8.rank_comparison(frame, "A", "B")
    for i, row in frame.iterrows():
        other = frame[frame.split != row.split]
        ranks = [((other[k] < row[k]).sum()+.5*(other[k] == row[k]).sum())/len(other)
                 for k in ("A", "B")]
        assert scores[i] == ranks[0]-ranks[1]


def test_m8_supervised_morphology_control():
    from certify_then_recover import downstream_contrasts as m8

    bio = pd.read_csv(RES / "m8_biological_contrasts.csv")
    morph = bio[bio.model == "morph_center"]
    assert len(morph) == 63 and set(morph.rule) == {"top_k", "youden_z", "half_count"}
    assert morph.score_validation.eq("non_nested_oof").all()
    assert morph.supervision.eq("supervised_morph_control").all()
    assert all(m8.supervision("morph_center", rule) == "supervised_morph_control"
               for rule in morph.rule.unique())


def test_m9_observed_penalty_identity_and_strict_K():
    from certify_then_recover import evalue_sharpening as m9

    for prob in (.002, .07, .2, .5, .83, .995):
        s = np.r_[np.linspace(.98*np.log1p(-prob)/prob, -.01, 200), 0., np.linspace(.01, 7, 300)]
        p = np.full_like(s, prob)
        q = 1-p
        R = m9._penalty(s, p)
        assert np.max(abs(q*np.exp(-p*s)+p*np.exp(q*s-R)-1)) < 1e-14
        k = np.divide(R, s*s, out=q/2, where=s != 0)
        assert (np.diff(k) < 0).all()
        np.testing.assert_allclose(m9._quadratic(s, p), k, atol=1e-14, rtol=0)


def test_m9_geometric_enclosures_on_real_graphs(small_sample_graphs):
    from certify_then_recover import evalue_sharpening as m9
    from certify_then_recover import recover_gppi as m7

    assert len(small_sample_graphs) == 16
    for g in small_sample_graphs:
        labels, _, D, _ = _independent_enumerate(g)
        k = labels.sum(1)
        touched = np.zeros_like(labels, bool)
        for i, j in zip(g.edges_u, g.edges_v):
            touched[:, i] |= labels[:, j] == 0
            touched[:, j] |= labels[:, i] == 0
        fraction = (touched*labels).sum(1)/np.maximum(k, 1)
        null = np.bincount(k, weights=fraction)/np.bincount(k)
        for estimand, values in ((m7.D, D), (m7.CONTACT, fraction-null[k])):
            lo, hi = m9.tight_graph_support(g, estimand)
            assert ((lo-1e-14 <= values) & (values <= hi+1e-14)).all()
            np.testing.assert_allclose([lo, hi], [values.min(), values.max()], atol=3e-13, rtol=0)
            # Also force the large-graph relaxations where truth is enumerable.
            l, u = m9._geometry(g, estimand == m7.CONTACT, exact_limit=0)
            assert l <= values.min()+1e-13 and u >= values.max()-1e-13


def test_m9_full_support_rejection_both_tails_and_batched_emptiness():
    from certify_then_recover import downstream_contrasts as m8
    from certify_then_recover import evalue_sharpening as m9
    from certify_then_recover import joint_pipeline as m10

    states = (np.arange(16)[:, None] >> np.arange(4)) & 1
    k = states.sum(1)
    d = (states[:, ::2] != states[:, 1::2]).mean(1)-k*(4-k)/6
    np.testing.assert_allclose([d.min(), d.max()], [-2/3, 1/3])
    a, p = np.full(8, 1/8), np.full(8, .2)
    keep = np.array([[True]*8, [False]*8])
    for side in (1, -1):
        y = np.full(8, side/3)
        box = np.tile(sorted([-side*2/3, side/3]), (8, 1))
        tails = m9._new_terms(y, a, p, box, keep, np.zeros((1, 8)), (m9.OPT,))[m9.OPT]
        t, logs, prior = tails[int(side < 0)]
        wealth = prior @ np.exp(logs[:, 0]-t*side/3)
        assert wealth == pytest.approx(131.914228905138, abs=1e-10, rel=0)
        lo, hi = m9._invert(tails, box[0])
        assert lo[0] > hi[0] and lo[1] <= hi[1]
        l, u = m9.exact_eb_evalue_ci(y, a, p, box, keep[0], method=m9.OPT)
        assert np.isfinite([l, u]).all() and l > u
        metrics = {}
        m8.interval_stats(metrics, "test", (lo[:1], hi[:1]), side/3, 0.)
        assert metrics["test_empty"] == 1 and sum(metrics.values()) == 1
        combined = m10.combine(-1., 1., .9, lo[:1], hi[:1])
        summary = m10.interval_stats(*combined, side/3)
        assert summary["empty"] == 1 and sum(summary.values()) == 1
    # Point support still needs an endpoint test, including the strict cutoff.
    terms = [(np.array([t]), np.log([[41., 40.]]), np.ones(1)) for t in (1., -1.)]
    lo, hi = m9._invert(terms, (0., 0.))
    assert lo[0] > hi[0] and lo[1] == hi[1] == 0.


def test_m9_m10_future_corruption_and_hidden_outcomes():
    from certify_then_recover import evalue_sharpening as m9
    from certify_then_recover import joint_pipeline as m10

    a = np.array([.125, .125, .25, .25, .25])
    p = np.array([.5, .25, .125, .75, .375])
    y = np.array([.2, -.4, .15, .3, -.2])
    x = np.array([.3, -.3, .1, -.2, -.1])
    bounds = np.tile([-.5, .5], (5, 1))
    keep, _ = _mask_law(p)
    starts = np.array([0, 2, 3, 4])
    order = np.random.default_rng(39).permuted(np.tile(np.arange(4), (len(keep), 1)), axis=1)
    rank = order.argsort(1)[:, [0, 0, 1, 2, 3]]
    fit = m10.m7.roi_beta
    beta = fit(y, x, a, p, keep, starts, order)
    changed = 0
    for step in range(4):
        hidden = rank >= step
        alt = fit(np.where(hidden, -.9*y, y), x, a, p, keep ^ hidden, starts, order)
        assert np.count_nonzero((alt != beta) & (rank <= step)) == 0
        changed += np.count_nonzero((alt != beta) & (rank > step))
    assert changed > 0
    ci = m10.intervals(y, a, p, bounds, keep, x, starts, order, beta, m10.LEVELS)
    for alpha, limits in ci.items():
        for i in (0, 3, 11, 23, 31):
            masked = np.where(keep[i], y, np.nan)
            actual = m9.exact_eb_evalue_ci(masked, a, p, bounds, keep[i], x, starts, order[i],
                                           alpha=alpha, method=m9.OPT)
            np.testing.assert_array_equal(actual, np.asarray(limits)[:, i])


@pytest.mark.parametrize("alpha2", [.025, .04, .05])
def test_m10_conditional_opt_exact_expectation(alpha2):
    import itertools
    from certify_then_recover import joint_pipeline as m10

    a = np.array([.125, .125, .25, .25, .25])
    p = np.array([.0625, .75, .25, .5, .875])
    x = np.array([.31, -.19, .07, -.21, .32])
    y = np.array([-.35, -.2, .51, -.15, .23])
    box = np.tile([-.4, .55], (5, 1))
    starts = np.array([0, 2, 3])
    keep, mass = _mask_law(p)
    for perm in itertools.permutations(range(3)):
        order = np.tile(perm, (len(keep), 1))
        beta = m10.m7.roi_beta(y, x, a, p, keep, starts, order)
        _check_opt_law(y, a, p, box, keep, mass, beta*x, alpha2)
        ci = m10.intervals(y, a, p, box, keep, x, starts, order, beta, m10.LEVELS)
        lo, hi = ci[alpha2]
        assert mass @ ((lo > a@y) | (hi < a@y)) <= alpha2
        assert (lo >= ci[.025][0]).all() and (hi <= ci[.025][1]).all()


@pytest.mark.parametrize("alpha1,alpha2", [(.01, .04), (.025, .025)])
def test_m10_route_a_exact_joint_error(alpha1, alpha2):
    """Two dependent uniform ranks, 399 calibrators, both orders and all masks."""
    from certify_then_recover import joint_pipeline as m10

    theta = 1/3
    # Leave at least one rank above the calibration cutoff for both splits.
    residual = np.r_[np.linspace(0, .18, 399), .99]
    n = len(residual)
    rank = math.ceil(n*(1-alpha1/2))
    q = np.array([conformal_quantile(np.delete(residual, i), alpha1/2) for i in range(n)])
    np.testing.assert_array_equal(q, np.where(np.arange(n) < rank, residual[rank], residual[rank-1]))
    a, p, y = np.full(8, .125), np.full(8, .2), np.full(8, theta)
    bounds = np.tile([-2/3, theta], (8, 1))
    starts = np.array([0, 4])
    keep, mass = _mask_law(p)
    false_stops = stops = 0
    fallback = []
    for i in range(n):
        pair = [i, i ^ 1]  # Each rank is uniform. The two ranks are dependent.
        proxy = theta-residual[pair]
        boxes = np.clip(np.column_stack([proxy-q[pair], proxy+q[pair]]), -2/3, theta)
        locked, frac, eff = m10.route_plan("A", boxes, np.array([16, 16]), .2)
        L, U = boxes.mean(0)
        assert (locked == (L > 0 or U < 0)).all()
        if locked.all():
            stops += 1
            false_stops += int(not L <= theta <= U)
            assert frac == eff == 0
            continue
        assert frac == 1 and eff == .2
        x = np.repeat(proxy, 4)
        for perm in ([0, 1], [1, 0]):
            order = np.tile(perm, (len(keep), 1))
            beta = m10.m7.roi_beta(y, x, a, p, keep, starts, order)
            ci = m10.intervals(y, a, p, bounds, keep, x, starts, order, beta, m10.LEVELS)
            lo, hi = ci[alpha2]
            fallback.append(mass @ ((lo > theta) | (theta > hi)))
    assert 0 < false_stops < stops < n and false_stops/n <= alpha1
    assert 0 < max(fallback) <= alpha2
    assert (false_stops+math.fsum(fallback)/2)/n <= alpha1+alpha2


def test_m10_heldout_labels_cannot_change_calibration_or_routing(all_graphs, monkeypatch):
    from certify_then_recover import joint_pipeline as m10

    fields = sorted(all_graphs, key=lambda g: (g.study, g.patient, g.field))
    outer = np.array([m10.m7.support(g, "D") for g in fields])
    panel = m10.panel(m10.ALL, m10.m5.ANNULUS, fields, outer)
    # Freeze a high-accuracy proxy to exercise finite calibration and actual locks.
    scores, rule = m10.proxy_scores(panel, "sim_98", "iid", 0, m10.m3.precompute_cholesky(fields))
    original = m10.fit_stage1(panel, scores, rule, True)
    predict = m10.predict_fold
    seen = set()

    reference = {(g.study, g.field): g.y_true for g in fields}

    def inspect_corrupted_fold(train, cal, test, *args):
        tr, ca, te = ({g.patient for g in split} for split in (train, cal, test))
        assert not (tr & ca or te & ca or te & tr or seen & te)
        seen.update(te)
        assert all(np.array_equal(g.y_true, 1-reference[g.study, g.field]) for g in test)
        return predict(train, cal, test, *args)

    monkeypatch.setattr(m10, "predict_fold", inspect_corrupted_fold)
    altered = m10.fit_stage1(panel, scores, rule, True, corrupt=True)
    assert seen == set(panel.units) and original[-1].size > 0
    for i in (0, 1, 3, 5):
        np.testing.assert_array_equal(original[i], altered[i])
    for z, changed in zip(original[2], altered[2], strict=True):
        np.testing.assert_array_equal(z, changed)
    assert original[4].keys() == altered[4].keys()
    active = 0
    for key, before in original[4].items():
        after = altered[4][key]
        np.testing.assert_array_equal(before, after)
        for route in ("A", "B", "C"):
            lk, frac, eff = m10.route_plan(route, before, panel.cells, .2)
            lk2, frac2, eff2 = m10.route_plan(route, after, panel.cells, .2)
            assert np.count_nonzero(lk != lk2) == 0 and (frac, eff) == (frac2, eff2)
            active += lk.sum()
    assert active > 0


def test_m8_csv_contrasts_regions_and_paired_references():
    bio, rec, reg, checks = [pd.read_csv(RES / f"m8_{name}.csv", float_precision="round_trip")
                             for name in ("biological_contrasts", "contrast_recovery",
                                          "multimodel_regions", "verification_checks")]
    keys = ["contrast", "design", "graph", "estimand", "model", "rule"]
    assert (len(bio), len(rec), len(reg), len(checks)) == (372, 768, 29, 207)
    assert checks.check.is_unique and checks.passed.all() and checks.violations.eq(0).all()
    assert (checks.max_abs_error <= checks.tolerance).all()
    assert not bio.duplicated(keys+["replicate"]).any() and not rec.duplicated(keys+["f"]).any()
    assert (np.diff(bio[["delta_min", "attained_low", "delta_true", "attained_high",
                         "delta_max"]], axis=1) >= -1e-8).all()
    assert not bio[bio.unit == "patient"].sharp_endpoints.any()
    assert bio.sign_reversal.sum() == 84 and not bio.significant_opposite.any()
    assert ((bio.attained_low < 0) & (bio.attained_high > 0)).all()
    linked = rec.join(bio.groupby(keys)[["delta_true", "delta_pred"]].mean(), on=keys,
                      rsuffix="_ref", validate="m:1")
    for name in ("delta_true", "delta_pred"):
        np.testing.assert_allclose(linked[name], linked[name+"_ref"], atol=1e-13, rtol=0)
    grid = reg[reg.section == "spatial_validation"]
    assert len(grid) == 12 and grid.n_windows.eq(1164).all() and grid.n_pt.eq(23).all()
    assert grid.n_patients_also_in_R38.eq(16).all() and grid.n_certified_patients.eq(0).all()
    assert grid.ecdf_reference.str.contains("frozen_other_fold_measured").all()
    np.testing.assert_allclose(grid.measured_square_um+grid.central_gap_um, 166.4)
    ck = grid[grid.marker_axis == "CK_vs_CD3"]
    assert len(ck) == 3 and ck.CK_query.eq("KRT8 (P05787)").all() and ck.CK_reference.eq("Pan-CK").all()
    assert ck.n_certified_components.eq(7).all() and ck.n_fields.eq(83).all()
    for d in (rec, grid):
        np.testing.assert_allclose(d.expected_cost/d.cost_units, d.f, atol=1e-13, rtol=0)
        assert (d.n_mc == d.n_predictors*d.draws_per_predictor).all()
        for method in ("e", "ht_e", "cgf", "eb", "eb_opt", "wald"):
            v = d.filter(regex=f"^{method}_(coverage|empty|bias_detection|sign_detection|sign_recovery|wrong_sign)$")
            assert v.shape[1] == 6 and ((v >= 0) & (v <= 1)).all().all()
            assert (v[method+"_coverage"]+v[method+"_empty"] <= 1+1e-14).all()
            np.testing.assert_allclose(v[method+"_sign_detection"], v[method+"_sign_recovery"] +
                                       v[method+"_wrong_sign"], atol=1e-14, rtol=0)
    ht = checks[checks.check.str.startswith("CRC_HT_E_eb_opt")].sort_values(["f", "rule"])
    gppi = rec[(rec.contrast == "Schurch_front_vs_Orion_bulk") & (rec.graph == "annulus_8_20") &
               (rec.model == "projected_T") & rec.rule.isin(ht.rule) & (rec.f >= .2)].sort_values(["f", "rule"])
    assert len(ht) == len(gppi) == 4 and ht.n.eq(10000).all()
    np.testing.assert_array_equal(ht[["rule", "f"]], gppi[["rule", "f"]])
    np.testing.assert_allclose(ht.ht_eb_opt_bias_detection, [.9174, .9138, 1., 1.])
    np.testing.assert_allclose(ht.ht_eb_opt_sign_recovery, [.2919, .2919, .8314, .8314])
    np.testing.assert_allclose(gppi.eb_opt_bias_detection, [.9108, .9170, 1., 1.])
    np.testing.assert_allclose(gppi.eb_opt_sign_recovery, [.2928, .2955, .8198, .8326])


def test_m9_csv_coverage_empty_sets_and_method_pairs():
    checks = pd.read_csv(RES / "m9_exact_checks.csv", float_precision="round_trip")
    assert len(checks) == 473 and checks.passed.all() and (checks.max_error <= checks.tolerance).all()
    assert checks.check.eq("full_support_rejection").sum() == 1
    assert checks[checks.check == "active_future_corruption"].diffs.eq(0).all()
    cohort = pd.read_csv(RES / "m9_width_power_comparison.csv")
    units = pd.read_csv(RES / "m9_single_unit_comparison.csv.gz")
    assert (len(cohort), len(units)) == (819, 11970)
    assert (cohort.empty_count.gt(0).sum(), cohort.empty_count.sum(), units.empty_count.sum()) == (29, 62, 0)
    keys = ["dataset", "graph", "estimand", "model", "rule", "method", "f"]
    for d, by in ((cohort, keys), (units, keys+["unit_id"])):
        assert not d.duplicated(by+["ci"]).any() and d.groupby(by).size().eq(7).all()
        assert (d.finite_sample == d.ci.ne("Wald")).all()
        assert (d.empty_count <= d.misses).all() and d.width.ge(0).all()
        np.testing.assert_allclose(d.coverage, 1-d.misses/d.n_mc, atol=1e-14, rtol=0)
        assert d[d.finite_sample].coverage.ge(.95).all()
        for event in ("event1_prob", "event2_prob"):
            valid = d[event].notna()
            assert (d.loc[valid, event] <= (1-d.empty_count/d.n_mc)[valid]+1e-14).all()
    orion = cohort[(cohort.dataset == "Orion_21pts") & (cohort.f == .2) &
                   (cohort.graph == "annulus_8_20") & (cohort.estimand == "D")]
    tab = orion.pivot(index="ci", columns="method", values="event2_prob")
    np.testing.assert_allclose(tab.loc[["E_m7", "E_m7_tight", "E_eb_opt"],
                                       ["coupled_HT_no_AI", "coupled_GPPI"]],
                               [[0., 0.], [.6016, .415], [.8718, .9093]])


def test_m10_csv_joint_guarantees_and_paired_costs():
    summary, costs, checks = [pd.read_csv(RES / f"m10_{name}.csv", float_precision="round_trip")
                              for name in ("joint_summary", "budget_savings", "exact_checks")]
    assert len(summary) == len(costs) == 11340 and len(checks) == 243
    assert checks.passed.all() and (checks.value <= checks.upper_limit).all()
    perturb = checks[checks.check.str.startswith("test_label_corruption_")]
    assert len(perturb) == 168 and perturb.value.eq(0).all() and perturb.changed_labels.gt(0).all()
    keys = ["dataset", "graph", "model", "rule", "fold", "route", "budget_mode", "alpha1", "f"]
    assert not summary.duplicated(keys).any() and not costs.duplicated(keys).any()
    common = summary.columns.intersection(costs.columns)
    pd.testing.assert_frame_equal(summary[common], costs[common], check_exact=True)
    assert summary.method.eq("E_eb_opt").all()
    np.testing.assert_allclose(summary.alpha1+summary.alpha2, .05, rtol=0, atol=1e-14)
    np.testing.assert_allclose(summary.cutoff_per_tail, 2/summary.alpha2)
    assert (summary.error_bound <= .05+1e-14).all()
    assert summary.verification_draws.sum() == 222920000 and summary.s2_empty_count.sum() == 3644
    used = summary[summary.verification_draws > 0]
    np.testing.assert_allclose(used.s2_coverage, 1-used.s2_misses/used.verification_draws, atol=1e-14, rtol=0)
    assert (used.s2_empty_count <= used.s2_misses).all()
    np.testing.assert_allclose(costs.cells_uncert+costs.cells_locked, costs.n_cells)
    np.testing.assert_allclose(costs.cells_expected/costs.n_cells, costs.f_net, atol=1e-13, rtol=0)
    marginal = summary.guarantee.eq("marginal_unit")
    assert marginal.sum() == 768 and summary.loc[marginal].filter(regex="^full_").isna().all().all()
    assert summary.loc[~marginal, "full_coverage"].ge(.95).all()
    bad = summary[marginal & summary.model.eq("sim_95") & (summary.rule == "iid") &
                  (summary.graph == "annulus_8_20") & (summary.fold == -1) &
                  (summary.budget_mode == "total_error_pooled") & (summary.f == .2)]
    assert set(bad.route) == {"B", "C"} and bad.n_predictors.eq(30).all() and bad.s2_wrong_sign.eq(0).all()
    np.testing.assert_allclose(bad.any_wrong_decision, 11/30)
    route_a = summary[summary.route.eq("A") & ~summary.oracle]
    assert route_a.n_locked.eq(0).all() and route_a.finite_rank_fraction.eq(0).all()
    real = route_a[(route_a.budget_mode == "total_error_pooled") & (route_a.alpha1 == .01) &
                   (route_a.split == "M3_by_study") & (route_a.fold == -1) & (route_a.f == .2)]
    assert len(real) == 20
    price = 100*(real.s2_width/real.width_at_05_same_set-1)
    np.testing.assert_allclose(price, real.price_pct)
    np.testing.assert_allclose(price.groupby(real.dataset).mean().round(2), [3.52, 4.20])


def test_m8_crc_pure_ht_from_fields(all_graphs):
    """Rebuild signed weights and sample masks independently of M8 recovery."""
    from certify_then_recover import evalue_sharpening as m9
    from certify_then_recover import recover_gppi as m7
    from certify_then_recover.stats_utils import seed

    fields = sorted((g for g in all_graphs if g.study in ("Schurch", "Orion")),
                    key=lambda g: (g.study, g.patient, g.core, g.field))
    meta = pd.DataFrame([(g.study, g.patient, g.core, g.n) for g in fields],
                        columns=["study", "patient", "core", "n"])
    assert len(fields) == 234 and meta.patient.nunique() == 46
    weights = (1 / (meta.groupby("patient").core.transform("nunique") *
                    meta.groupby(["patient", "core"]).n.transform("size")) /
               meta.groupby("study").patient.transform("nunique")).to_numpy()
    signs = np.where(meta.study == "Schurch", 1., -1.)
    y = signs*np.array([(g.y_true[g.edges_u] != g.y_true[g.edges_v]).mean() -
                        2*g.y_true.sum()*(g.n-g.y_true.sum())/(g.n*(g.n-1)) for g in fields])
    truth = weights @ y
    bounds = np.sort(signs[:, None]*np.array([m9.tight_graph_support(g) for g in fields]), axis=1)
    checks = pd.read_csv(RES / "m8_verification_checks.csv").dropna(subset=["rule", "f"])
    checks = checks.set_index(["rule", "f"], verify_integrity=True)
    rec = pd.read_csv(RES / "m8_contrast_recovery.csv")
    name = "Schurch_front_vs_Orion_bulk"
    for f in (.2, .3):
        p = m7.probabilities(weights, meta.n.to_numpy(), meta.study.to_numpy(), f)
        rng = np.random.default_rng(seed(("m8roi", (name, "cohort", f))))
        keep = rng.random((10000, len(fields))) < p
        lo, hi = m9.exact_eb_evalue_ci(y, weights, p, bounds, keep, method=m9.OPT)
        valid = lo <= hi
        for rule in ("top_k", "youden_z"):
            row = rec[(rec.contrast == name) & (rec.graph == "annulus_8_20") &
                      (rec.model == "projected_T") & (rec.rule == rule) & (rec.f == f)].squeeze()
            assert abs(row.delta_true-truth) < 1e-14
            assert abs(row.mean_cost-(keep @ meta.n.to_numpy()).mean()) < 1e-10
            measured = [np.mean((lo <= truth) & (truth <= hi)), np.maximum(0, hi-lo).mean(),
                        np.mean(valid & ((lo > row.delta_pred) | (hi < row.delta_pred))),
                        np.mean(valid & (lo > 0) & (truth > 0))]
            cols = ["ht_eb_opt_"+key for key in ("coverage", "width", "bias_detection", "sign_recovery")]
            np.testing.assert_allclose(measured, checks.loc[(rule, f), cols].to_numpy(float),
                                       rtol=0, atol=1e-13)

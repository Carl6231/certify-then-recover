"""Numerical checks that require only the package and the published tables."""
import itertools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import certify_then_recover as ctr
from certify_then_recover import active_audit as m6
from certify_then_recover import evalue_sharpening as m9
from certify_then_recover import identification as m1
from certify_then_recover import joint_pipeline as m10
from certify_then_recover import multigraph_msight as m5
from certify_then_recover import recover_gppi as m7
from certify_then_recover.stats_utils import RESULTS

ROOT = Path(__file__).resolve().parents[1]


def test_package_api():
    assert ctr.__version__ == "1.0.0"
    assert ctr.solve_bounds is m1.solve_bounds and ctr.solve_radius is m1.solve_radius
    assert ctr.solve_msight_bounds is m5.solve_msight_bounds
    assert ctr.solve_bounds_fixed is m6.solve_bounds_fixed
    assert ctr.roi_beta is m7.roi_beta and ctr.roi_estimate is m7.roi_estimate
    assert ctr.route_plan is m10.route_plan and ctr.tight_graph_support is m9.tight_graph_support
    assert all(getattr(ctr, name) is not None for name in ctr.__all__)


@pytest.fixture(scope="module")
def small():
    # An irregular graph, including an isolated cell. Enumerate independently of M1.
    xy = np.array([(0, 0), (10, 0), (0, 12), (19, 9), (28, 11),
                   (27, 25), (40, 23), (90, 90)], float)
    n = len(xy)
    u, v, dist = m1.build_edges(xy)
    inc = [[] for _ in range(n)]
    for e, (i, j) in enumerate(zip(u, v)):
        inc[i].append((j, e))
        inc[j].append((i, e))
    adj = [np.array([j for j, _ in row], np.int32) for row in inc]
    z = np.array([1, 1, 1, 0, 0, 0, 0, 1], np.int8)
    g = ctr.FieldGraph("demo", "p", "c", "f", "site", False, False, n, len(u),
                       u, v, dist, np.bincount(np.r_[u, v], minlength=n), adj, inc,
                       1 - z, np.arange(n, dtype=np.uint64), {}, xy, np.arange(n))
    states = np.array(list(itertools.product((0, 1), repeat=n)), np.int8)
    k = states.sum(1)
    d = (states[:, u] != states[:, v]).mean(1) - k * (n - k) / (n * (n - 1) / 2)
    raw = np.array([sum(any(row[j] == 0 for j in adj[i]) for i in np.flatnonzero(row))
                    / max(1, row.sum()) for row in states])
    centered = raw - np.array([raw[k == count].mean() for count in k])
    fp, fn = (states < z).sum(1), (states > z).sum(1)
    return SimpleNamespace(g=g, z=z, states=states, d=d, raw=raw, centered=centered, fp=fp, fn=fn)


def assert_extrema(fit, values):
    lo, hi = values.min(), values.max()
    np.testing.assert_allclose([fit.L_dual, fit.L_primal, fit.U_primal, fit.U_dual],
                               [lo, lo, hi, hi], atol=1e-9, rtol=0)


@pytest.mark.parametrize("exact", [False, True])
def test_m1_milp_and_exact_flip_radius(small, exact):
    s = small
    ok = (s.fp == 2) & (s.fn == 1) if exact else (s.fp <= 2) & (s.fn <= 1)
    fit = ctr.solve_bounds(s.g, s.z, b_fp=2, b_fn=1, exact_counts=exact)
    assert fit.stage_decided == 4 and not fit.infeasible
    assert_extrema(fit, s.d[ok])
    for witness in (fit.witness_min, fit.witness_max):
        assert np.any(np.all(s.states[ok] == witness, axis=1))
    dz = s.d[(s.fp + s.fn) == 0].item()
    distance = (s.fp + s.fn)[s.d * dz <= 1e-14].min()
    result = ctr.solve_radius(s.g, s.z, target_mode="zero", max_bnb_depth=5 if exact else 0)
    assert result.certified_exact and result.radius_lb == result.radius == distance
    assert np.count_nonzero(result.witness_y != s.z) == distance
    assert result.witness_D * dz <= 1e-12


@pytest.mark.parametrize("exact", [False, True])
def test_m5_contact_milp_and_geary(small, exact):
    s = small
    for row, d, raw, delta in zip(s.states, s.d, s.raw, s.centered):
        assert m5.ftb(s.g, row) == pytest.approx(raw, abs=1e-14)
        assert m5.delta_ftb(s.g, row) == pytest.approx(delta, abs=1e-14)
        result = m5.mixing(s.g, row)
        if 0 < row.sum() < s.g.n:
            assert result["H_mix"] * (result["C_geary"] - 1) == pytest.approx(d, abs=1e-13)
        else:
            assert result["D"] == 0 and np.isnan(result["C_geary"])
    ok = (s.fp == 2) & (s.fn == 1) if exact else (s.fp <= 2) & (s.fn <= 1)
    fit = m5.solve_msight_bounds(s.g, s.z, 2, 1, exact_counts=exact)
    assert fit.milp_status_min == fit.milp_status_max == 0
    assert_extrema(fit, s.centered[ok])


@pytest.mark.parametrize("exact", [False, True])
def test_m6_active_reveals(small, exact):
    s = small
    ok = (s.fp == 2) & (s.fn == 1) if exact else (s.fp <= 2) & (s.fn <= 1)
    target = s.states[(s.fp == 2) & (s.fn == 1)][3]
    revealed = np.zeros(s.g.n, bool)
    previous = np.inf
    for index in np.argsort(-s.g.degree, kind="stable"):
        revealed[index] = True
        ok &= s.states[:, index] == target[index]
        fit = m6.solve_bounds_fixed(s.g, s.z, 2, 1, revealed, target[revealed],
                                    exact_counts=exact, force_milp=True)
        assert not fit.infeasible and fit.W_dual <= previous + 1e-9
        assert_extrema(fit, s.d[ok])
        previous = fit.W_dual
    assert abs(previous) < 1e-10
    mismatch = m6.solve_bounds_fixed(s.g, s.z, 0, 0, revealed, target)
    assert mismatch.infeasible


def test_m7_whole_roi_unbiasedness_and_predictable_control():
    y = np.array([.2, -.35, .14, -.08, .27])
    x = np.array([.3, -.1, .22, -.15, .35])
    a, p = np.array([.1, .2, .3, .15, .25]), np.array([.25, .7, 1., .3, .6])
    starts = np.array([0, 2, 3])
    keep = np.array(list(itertools.product((False, True), repeat=len(p))))
    keep = keep[keep[:, 2]]
    mass = np.prod(np.where(keep, p, 1 - p), axis=1)
    assert mass.sum() == pytest.approx(1.)
    for perm in itertools.permutations(range(len(starts))):
        order = np.tile(perm, (len(keep), 1))
        beta = m7.roi_beta(y, x, a, p, keep, starts, order)
        est, variance = m7.roi_estimate(y, a, p, keep, beta * x)
        assert mass @ est == pytest.approx(a @ y, abs=1e-13)
        assert mass @ (est - a @ y)**2 == pytest.approx(mass @ variance, abs=1e-13)
        ranks = np.repeat(np.argsort(perm), np.diff(np.r_[starts, len(y)]))
        assert (beta[:, ranks == 0] == 0).all() and beta.max() > 0
        for rank in range(len(starts)):
            future = ranks >= rank
            altered = m7.roi_beta(np.where(future, -y, y), x, a, p,
                                  keep ^ future, starts, order)
            np.testing.assert_array_equal(altered[:, ranks <= rank], beta[:, ranks <= rank])


def test_m7_unobserved_fields_can_be_interleaved():
    p, a, x = np.full(5, .4), np.full(5, .2), np.linspace(.1, .5, 5)
    keep = np.array([[False, True, False, True, True]])
    starts, order = np.arange(5), np.arange(5)[None]
    y = np.array([.5, .1, .2, .4, .3])
    observed = np.where(keep[0], y, np.nan)
    def compute(values):
        beta = m7.roi_beta(values, x, a, p, keep, starts, order)
        return m7.roi_estimate(values, a, p, keep, beta * x)
    np.testing.assert_array_equal(compute(observed), compute(y))
    observed[1] = np.nan
    with pytest.raises(ValueError, match="verified outcome"):
        compute(observed)


@pytest.mark.parametrize("failed", [False, True])
def test_m7_verify_only_and_exit_status(monkeypatch, tmp_path, failed):
    # Isolate CLI control flow from the expensive cohort simulation.
    ep = SimpleNamespace(pop=SimpleNamespace(name=m7.ALL))
    monkeypatch.setattr(sys, "argv", ["recover_gppi", "--verify-only", "--workers", "1"])
    monkeypatch.setattr(m7, "RESULTS", tmp_path)
    monkeypatch.setattr(m7, "enumerate_designs", lambda: [])
    monkeypatch.setattr(m7, "load_endpoints", lambda checks: [ep])
    monkeypatch.setattr(m7, "exact_efficiency", lambda ep, f: [])
    def one_row(ep, f, draws, simulation, verify):
        assert verify and draws == 500
        return [dict(dataset=ep.pop.name, f=f, graph="g", estimand="D", model="m", rule="r", method="HT")]
    monkeypatch.setattr(m7, "cohort_mc", one_row)
    monkeypatch.setattr(m7, "diagnostics", lambda *args: None)
    monkeypatch.setattr(m7, "gate_report", lambda *args: [True] * 6 + [not failed])
    assert m7.main() == int(failed)
    assert not list(tmp_path.iterdir())


def test_m9_exact_observed_penalty_identity():
    for p in (.002, .08, .2, .5, .98):
        q = 1 - p
        s = np.linspace(.99 * np.log(q) / p, 8., 500)
        R = m9._penalty(s, p)
        np.testing.assert_allclose(q * np.exp(-p * s) + p * np.exp(q * s - R),
                                   1., atol=2e-14, rtol=0)


def test_m9_tight_support(small):
    for estimand, values in ((m7.D, small.d), (m7.CONTACT, small.centered)):
        bounds = ctr.tight_graph_support(small.g, estimand)
        np.testing.assert_allclose(bounds, [values.min(), values.max()], atol=3e-13, rtol=0)


@pytest.mark.parametrize("side", [1, -1])
def test_m9_eight_field_single_tail_rejection(side):
    # Two disjoint edges on four cells have support [-2/3, 1/3]. Reflect for the other tail.
    states = np.array(list(itertools.product((0, 1), repeat=4)))
    k = states.sum(1)
    d = (states[:, ::2] != states[:, 1::2]).mean(1) - k * (4 - k) / 6
    support = np.array([(side * d).min(), (side * d).max()])
    np.testing.assert_allclose(support, sorted([-side * 2/3, side/3]))
    a, p, y = np.full(8, 1/8), np.full(8, .2), np.full(8, side/3)
    bounds = np.tile(support, (8, 1))
    keep = np.array([[True] * 8, [False] * 8])
    terms = m9._new_terms(y, a, p, bounds, keep, np.zeros((1, 8)), (m9.OPT,))[m9.OPT]
    t, logs, prior = terms[int(side < 0)]
    wealth = prior @ np.exp(logs[:, 0] - t * side/3)
    assert wealth == pytest.approx(131.914228905138, abs=1e-10, rel=0)
    assert wealth > 2/.05
    lo, hi = m9._invert(terms, support)
    assert lo[0] > hi[0] and lo[1] <= hi[1]
    left, right = ctr.E_eb_opt(y, a, p, bounds, keep[0])
    assert left > right and m10.sign(left, right) == 0


def test_m10_alpha_splitting_and_route_invariants():
    assert set(m10.SPLITS) == {(.025, .025), (.01, .04)}
    for route, mode, a1, a2, f in m10.designs():
        assert a1 + a2 == pytest.approx(.05)
        if route == "S2_only":
            assert a1 == 0 and mode == "none"
        else:
            assert (a1, a2) in m10.SPLITS and (route != "C" or f == .2)
    boxes = np.array([[.1, .4], [-.2, .2], [-.4, -.1]])
    cells = np.array([30, 20, 50])
    locked, frac, eff = m10.route_plan("A", boxes, cells, .2)
    assert not locked.any() and frac == 1 and eff == .2
    locked, frac, eff = m10.route_plan("A", boxes + 1, cells, .2)
    assert locked.all() and frac == eff == 0
    for route in ("B", "C"):
        locked, frac, eff = m10.route_plan(route, boxes, cells, .2)
        np.testing.assert_array_equal(locked, [True, False, True])
        assert frac == pytest.approx(.2)
        assert eff == pytest.approx(.2 if route == "B" else 1.)
        assert frac * eff <= .2
    assert m10.route_plan("C", boxes, np.array([45, 5, 50]), .2)[2] == 1.
    lo, hi = m10.combine(-.3, .1, 2/3, np.array([.5]), np.array([-.5]))
    assert lo[0] > hi[0]


def test_derived_table_inventory_and_checks():
    expected = {1: 3, 2: 3, 3: 4, 4: 4, 5: 5, 6: 6, 7: 5, 8: 4, 9: 3, 10: 3}
    for module, count in expected.items():
        files = sorted(RESULTS.glob(f"m{module}_*.csv*"))
        assert len(files) == count
        for path in files:
            sample = pd.read_csv(path, nrows=1)
            assert len(sample) == 1 and len(sample.columns) >= 3 and sample.columns.is_unique
            assert not sample.columns.str.startswith("Unnamed:").any()
    for name, n in [("m7_design", 54), ("m8_verification", 207), ("m9_exact", 473), ("m10_exact", 243)]:
        checks = pd.read_csv(RESULTS / f"{name}_checks.csv")
        assert {"check", "n", "passed"} <= set(checks)
        assert len(checks) == n and checks.passed.eq(True).all()


def test_manuscript_certification_counts():
    fields = pd.read_csv(RESULTS / "m2_field_bounds.csv.gz").query("model == 'vm_CD3'")
    assert len(fields) == 686 and fields.patient.nunique() == 112
    assert fields.inv_non_id.sum() == 674 and fields.inv_sub05.sum() == 634
    radius = pd.read_csv(RESULTS / "m1_radius.csv.gz").query("source == 'vm_CD3'")
    assert len(radius) == 686 and radius.r_zero.median() == 2
    passive = pd.read_csv(RESULTS / "m3_conformal_patients.csv.gz").query(
        "model == 'vm_CD3' and rule == 'half_count' and budget_mode == 'total_error_pooled' and tier == 'L1_joint'"
    )
    assert len(passive) == passive.patient.nunique() == 112 and passive.certified.sum() == 0
    active = pd.read_csv(RESULTS / "m6_active_audit_patients.csv.gz").query(
        "regime == 'vm_CD3' and budget_mode == 'conformal_total' and strategy == 'graph_risk' and reveal_frac == .3"
    )
    edges = fields.groupby(["study", "patient"]).m.sum()
    active = active.set_index(["study", "patient"], verify_integrity=True).join(edges)
    assert len(active) == 112 and active.certified.sum() == 2
    multi = active.loc[active.m > 1]
    assert len(multi) == 110 and multi.certified.sum() == 0


def test_manuscript_paired_width_and_joint_guarantees():
    widths = pd.read_csv(RESULTS / "m9_width_power_comparison.csv")
    keys = ["dataset", "graph", "estimand", "model", "rule", "method", "f"]
    pair = widths.pivot(index=keys, columns="ci", values="width")
    reduction = 100 * (1 - pair.E_eb_opt / pair.E_m7)
    assert len(pair) == 117 and (reduction > 0).all()
    assert round(reduction.median(), 2) == 65.18
    exact = widths[widths.ci == "E_eb_opt"]
    assert round(100 * exact.coverage.min(), 2) == 99.59 and exact.empty_count.sum() == 62
    joint = pd.read_csv(RESULTS / "m10_joint_summary.csv")
    assert len(joint) == 11340
    np.testing.assert_allclose(joint.alpha1 + joint.alpha2, .05)
    assert (joint.error_bound <= .05 + 1e-14).all()
    marginal = joint.guarantee == "marginal_unit"
    assert marginal.sum() == 768 and joint.loc[marginal].filter(regex="^full_").isna().all().all()
    route_a = joint[joint.route == "A"]
    maxima = route_a.groupby("scope").max_joint_error.max()
    assert maxima["heldout_fold"] == pytest.approx(.007)
    assert maxima["pooled_oof"] == pytest.approx(.011)
    nonoracle = route_a[~route_a.oracle]
    assert len(nonoracle) == 3024 and nonoracle.n_locked.eq(0).all()


def test_quickstart(tmp_path):
    example = ROOT / "examples" / "quickstart_synthetic_tissue.py"
    run = subprocess.run([sys.executable, str(example)], cwd=tmp_path, check=True,
                         env=dict(os.environ, CTR_BENCHMARK_ROOT="/nonexistent",
                                  CTR_RESULTS_DIR=str(tmp_path / "absent")),
                         capture_output=True, text=True, timeout=30)
    for text in ("FP = FN = 2", "+0.2286 / -0.1714", "r_*(0)", "Graph-PPI", "E_eb_opt", "Route A"):
        assert text in run.stdout
    assert not list(tmp_path.iterdir())

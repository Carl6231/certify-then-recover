"""M10. Certify then recover D, with one prespecified design per inference.

Run python -m certify_then_recover.joint_pipeline.
Only the three m10_*.csv outputs are written. --check runs in memory.

The deployment experiment is one held-out fold. Training, calibration and test
patients are disjoint. For comparison with M7/M9, pooled_oof also evaluates the
full retrospective fixed population, with each patient's rule fit out of fold.
Peers' labels may be used across folds. It is not a single prospective holdout.
Synthetic scores and tissue membership are fixed inputs. Oracle counts are
retrospective side information, never inputs to the conformal branch.

For N targets use alpha1/N for simultaneous Stage 1 (A), by a union bound.
Exchangeability with calibration conditional on training is required for
nontrivial conformal guarantees. A missing conformal rank gives full support.
B/C use marginal alpha1. For any *prespecified* unit the event "its lock
misses OR the uncovered group's CI misses" has probability <= alpha1+alpha2.
This is neither conditional validity among selected locks nor a family bound
over all marginal locks. Only simultaneous or deterministic locks can enter
a guaranteed full-cohort interval. All claims are per design, not simultaneous
over different predictors, graphs, routes or alpha splits.

Given the pre-audit information and finite tissues, the sampled population,
probabilities and order law are fixed. ROI inclusions are independent. M7's
exclusive-prefix control b is predictable, so E[b+I(Y-b)/p | past]=Y.
M9's observed-penalty factors have conditional mean 1. Iterated expectation,
Markov at 2/alpha2 and a union bound give conditional miss probability <=
alpha2. Thus on A, P(false stop or fallback miss) <= alpha1+alpha2, even if
the two stages are dependent. On simultaneous locks the same bound follows
by convex combination with *unit*, not cell, weights. Poisson costs are exact
in expectation. Realized costs and Monte Carlo diagnostics are separate.

Reading the CSVs
----------------
Each row averages over n_predictors realizations of one rule. Counts of
verification draws, misses and empty intervals are summed. A reused draw
is not an independent replicate across policies. The pooled_oof row (fold
-1) and the five heldout_fold rows use the same tissues. Do not pool them.
The two simulated error structures (iid and spatial_corr) use paired
innovations. Accuracy is a generator parameter. cell_accuracy is observed.

For A, n_locked counts units spared by a cohort stop, not individual
certificates. For B/C, stage1_lock_miss and stage1_false_sign divide by all
units. joint_error includes CI misses. joint_decision_error counts wrong
directions only. The any_* columns describe the whole family empirically.
No full_* inference is made for marginal locks. The oracle knows field
FP/FN counts. oracle_enumerated_fraction reports the fraction of fields
with enumerated extrema. The rest use conservative outer bounds.

s2_* metrics average only over runs that reached Stage 2 (n_with_s2).
f_eff and f_net include zero at a complete stop. saved_pct is relative
to the expected whole-cohort budget f. price_pct compares mean widths on
identical routed populations and masks with alpha2=.05. C gains compare
to B on the same uncertified targets. Power means detecting the correct
nonzero sign, and proxy detection means lower bound > proxy. Empty sets
count as misses with zero width and no directional call.
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import itertools
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

if __name__ in ("__main__", "__mp_main__"):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtri

from certify_then_recover import certify as m3
from certify_then_recover import evalue_sharpening as m9
from certify_then_recover import recover_gppi as m7
from certify_then_recover.evalue_sharpening import exact_eb_evalue_ci, tight_graph_support
from certify_then_recover.recover_gppi import ALL, ORION, LUNG, BUDGETS, active_audit as m6, m5
from certify_then_recover.stats_utils import RESULTS, STUDIES, seed

TOTAL, WORST, ORACLE = "total_error_pooled", "worst_window", "exact_fpfns"
SPLITS = ((.025, .025), (.01, .04))
LEVELS = (.05, .04, .025)
GRAPHS = (m5.ANNULUS, m5.CLINICAL)
REAL = (*m7.REAL, ("projected_T", "youden_z"))
EPS, NA = 1.e-10, np.nan
require = m7._require


def sign(lo, hi):
    """An empty set is a miss and never determines a direction."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    return np.where(lo <= hi, (lo > EPS).astype(int) - (hi < -EPS).astype(int), 0)


def mix(g, z):
    return np.count_nonzero(z[g.edges_u] != z[g.edges_v])/g.m - g.hmix_table[z.sum()]


def intersection(box, outer):
    # Pad before intersecting with M9's certified geometry.
    box = np.asarray(box) + [-2.e-12, 2.e-12]
    lo = np.maximum(box[..., 0], outer[..., 0])
    hi = np.minimum(box[..., 1], outer[..., 1])
    require(np.all(lo <= hi), "inconsistent bounds")
    return np.stack([lo, hi], axis=-1)


@lru_cache(maxsize=2048)
def choices(n, k):
    if k == 0:
        return np.empty((1, 0), int)
    return np.array(list(itertools.combinations(range(n), k)), int)


def oracle_box(g, z, fp, fn, adj, limit=4096):
    """Known FP/FN equalities as in M2/M6. Enumerate small sets exactly.

    In the rest use rigorous outer extrema. The cut changes by the sum of
    single-flip gains, plus twice the flipped cross edges minus twice the
    flipped same-class edges. Charge each endpoint at most its number of
    possible flipped neighbors of the appropriate class. No observed flip
    locations enter this calculation.
    """
    k = int(z.sum())
    h = np.count_nonzero(z[g.edges_u] != z[g.edges_v])
    null = g.hmix_table[k-fp+fn]
    if not fp+fn:
        return (h/g.m-null, h/g.m-null), True
    a, b = np.flatnonzero(z), np.flatnonzero(1-z)
    diff = np.bincount(np.r_[g.edges_u, g.edges_v],
                       np.tile(z[g.edges_u] != z[g.edges_v], 2), minlength=g.n)
    gain = g.degree - 2*diff
    na, nb = math.comb(k, fp), math.comb(g.n-k, fn)
    if na*nb <= limit and fp+fn <= 16:
        i = np.repeat(a[choices(k, fp)], nb, axis=0)
        j = np.tile(b[choices(g.n-k, fn)], (na, 1))
        v = np.column_stack((i, j))
        cuts = h + gain[v].sum(1)
        for s in range(1, fp+fn):
            t = v[:, s, None]
            cuts -= 2*(adj[t, v[:, :s]] * np.where(z[t] == z[v[:, :s]], 1, -1)).sum(1)
        return (cuts.min()/g.m-null, cuts.max()/g.m-null), True
    lower = upper = h
    for ix, r, other in ((a, fp, fn), (b, fn, fp)):
        if r:
            lower += np.sort(gain[ix]-np.minimum(g.degree[ix]-diff[ix], r-1))[:r].sum()
            upper += np.sort(gain[ix]+np.minimum(diff[ix], other))[-r:].sum()
    return (max(0., lower/g.m)-null, min(1., upper/g.m)-null), False


def knapsack(value, weights, count, risk):
    """Upper bound a binary gain with count and L1 budgets by LP duality."""
    positive = value > 0
    v, w = value[positive], weights[positive]
    if count == 0 or risk <= 0 or not len(v):
        return 0.
    top = np.sort(v)[-count:].sum()
    if w.sum() <= risk:
        return top
    # Every nonnegative multiplier is safe, even if the LP optimum is tied.
    r = v/w
    ix = np.argsort(-r)
    j = min(np.searchsorted(np.cumsum(w[ix]), risk), len(ix)-1)
    t = r[ix[j]]
    return min(top, t*risk + np.maximum(v-t*w, 0.).sum())


def l1_box(fields, zlist, weights, within, count, risk, caps=None):
    """Certified outer endpoints, with variable k, for M3 L1_joint.

    For u predicted positives and v predicted negatives flipped, the change
    in -Hmix is [-(n-2k)(v-u)+(v-u)^2]/choose(n,2). Drop the square below
    and use (v-u)^2 <= cap_fp*u + cap_fn*v above. The cut bound is the same
    endpoint argument as oracle_box, with caps instead of equalities.
    """
    risk = max(0., risk) + m3.EPS_TOL
    d, lower, upper = 0., [], []
    for g, z, w, a in zip(fields, zlist, weights, within, strict=True):
        d += a*mix(g, z)
        k = int(z.sum())
        r, s = caps if caps is not None else (min(count, k), min(count, g.n-k))
        def affordable(ww, n):
            return min(n, np.searchsorted(np.cumsum(np.sort(ww)), risk + EPS, side="right"))
        r, s = affordable(w[z == 1], r), affordable(w[z == 0], s)
        same_cap, diff_cap = np.where(z, r, s), np.where(z, s, r)
        active = (same_cap > 0) & (w <= risk+EPS)
        _, gain, same, diff = m7.ident._edge_gain_arrays(g, z)
        N = g.n*(g.n-1)//2
        linear = -(g.n-2*k)*(1.-2.*z)/N
        lo = (gain-np.minimum(same, np.maximum(same_cap-1, 0)))/g.m + linear
        hi = (gain+np.minimum(diff, diff_cap))/g.m + linear + same_cap/N
        lower.append(-a*lo*active)
        upper.append(a*hi*active)
    w = np.concatenate(weights)

    def bound(parts):
        v = np.concatenate(parts)
        result = knapsack(v, w, count, risk)
        if caps is not None:
            result = min(result, sum(knapsack(v[zlist[0] == lab], w[zlist[0] == lab],
                                              n, risk) for lab, n in zip((1, 0), caps)))
        return result
    return d-bound(lower), d+bound(upper)


def patient_box(fields, states, within, outer, mode, q):
    """Read only predictions, fitted risk summaries and calibration quantiles."""
    z = [st["yh"] for st in states]
    w = [st["w"] for st in states]
    if mode == TOTAL:
        n = sum(g.n for g in fields)
        mu = sum(st["mu_w"] for st in states)
        sigma = math.sqrt(1.+sum(st["sig_w"]**2-1 for st in states))
        box = l1_box(fields, z, w, within, m3._count_budget(q[0], n), mu + q[1]*sigma)
        return intersection(box, within @ outer)
    boxes = []
    for g, st, zz, ww in zip(fields, states, z, w, strict=True):
        caps = (m3._count_budget(q[0], st["khat"]), m3._count_budget(q[0], st["bhat"]))
        boxes.append(l1_box([g], [zz], [ww], [1.], sum(caps),
                            st["mu_w"] + q[1]*st["sig_w"], caps))
    return within @ intersection(boxes, outer)


@dataclass
class Panel:
    name: str
    graph: str
    pop: m7.Population
    outer: np.ndarray
    adj: list
    y: np.ndarray
    within: np.ndarray
    units: np.ndarray
    idx: list
    support: np.ndarray
    truth: np.ndarray
    cells: np.ndarray

    def reduce(self, v):
        return np.add.reduceat(self.within[:, None]*v, self.pop.starts, axis=0)


def panel(name, graph, fields, outer):
    pop = m7.population(name, fields)
    units = pop.units[pop.starts]
    within = pop.a*len(units)
    idx = np.split(np.arange(len(fields)), pop.starts[1:])
    adj = []
    for g in fields:
        a = np.zeros((g.n, g.n), np.int8)
        a[g.edges_u, g.edges_v] = a[g.edges_v, g.edges_u] = 1
        adj.append(a)
    y = np.array([mix(g, g.y_true) for g in fields])
    require(((outer[:, 0] <= y) & (y <= outer[:, 1])).all(), "geometry")
    return Panel(name, graph, pop, outer, adj, y, within, units, idx,
                 np.add.reduceat(within[:, None]*outer, pop.starts, axis=0),
                 np.add.reduceat(within*y, pop.starts),
                 np.add.reduceat(pop.n, pop.starts))


def folds(P, simulated):
    """Use each real study's M3 tag, the pooled M3 ladder tag or the M6 core split."""
    fs = P.pop.fields
    if P.name == LUNG:
        parts = [list(m6.patient_splits(fs))]
    else:
        groups = [(ALL, fs)] if simulated else [
            (s, [g for g in fs if g.study == s]) for s in STUDIES if s in P.pop.study]
        parts = [[(i, *split) for i, split in enumerate(m3._locked_splits(gs, tag, False))]
                 for tag, gs in groups]
    seen = set()
    for block in parts:
        for fold, tr, cal, test in block:
            require(not (tr & test or cal & test or tr & cal or seen & test), "split leakage")
            seen |= test
            yield fold, tr, cal, test
    require(seen == set(P.units), "incomplete test folds")


def predict_fold(train, cal, test, score_fn, rule, levels):
    """The calibration object sees train/cal only. Blind M3's evaluation-only fields."""
    test = [replace(g, y_true=np.zeros(g.n, np.int8)) for g in test]
    if rule == "m6":
        tau = m6._youden(np.concatenate([score_fn(g) for g in train]),
                         np.concatenate([g.y_true for g in train]))
        labels = [(score_fn(g) >= tau).astype(np.int8) for g in test]
    else:
        predict = m3.fit_nonoracle_predictor(train, score_fn, rule)
        labels = [predict(g)[1] for g in test]
    n = len({g.patient for g in cal})
    fitted = {}
    for level in levels:
        if math.ceil((n+1)*(1-level)) > n:
            # The extra atom is +infinity for every joint score. No fit can
            # change this. Avoid expensive L1 regressions with no finite rank.
            continue
        require(rule != "m6", "new lung sample size requires M6 predictor in L1 calibration")
        for mode in (TOTAL, WORST):
            obj = m3.fit_split_conformal(train, cal, {}, score_fn, rule, mode, alpha=level)
            q = tuple(obj["q_joint"])
            require(obj["n_cal"] == n and np.isfinite(q).all(), "joint quantile")
            # M3's evaluator also computes retrospective diagnostics. None pass this boundary.
            keep = ("yh", "w", "mu_w", "sig_w", "khat", "bhat")
            states = [{k: v for k, v in obj["eval_field_state"](g).items() if k in keep}
                      for g in test]
            require(all(np.array_equal(s["yh"], z) for s, z in zip(states, labels)), "predictor")
            fitted[level, mode] = q, states
    return labels, fitted


def fit_stage1(P, scores, rule, simulated, corrupt=False):
    fs, N = P.pop.fields, len(P.units)
    split = list(folds(P, simulated))
    fold_id = np.full(N, -1)
    cal_n = np.zeros(N, int)
    for f, tr, cal, te in split:
        u = np.isin(P.units, list(te))
        fold_id[u], cal_n[u] = f, len(cal)
    levels = {a/d for a, _ in SPLITS for d in (1, N, *np.bincount(fold_id))}
    boxes = {(a, mode): P.support.copy() for a in levels for mode in (TOTAL, WORST)}
    pred, quantiles = [None]*len(fs), []
    for f, tr, cal, te in split:
        train, calibration = [[g for g in fs if g.patient in group] for group in (tr, cal)]
        test_ix = [i for i, g in enumerate(fs) if g.patient in te]
        test = [fs[i] for i in test_ix]
        if corrupt:
            test = [replace(g, y_true=1-g.y_true) for g in test]
        zs, fit = predict_fold(train, calibration, test, lambda g: scores[g.study, g.field],
                               rule, sorted(levels))
        for i, z in zip(test_ix, zs, strict=True):
            pred[i] = z
        test_by_id = dict(zip(test_ix, test))
        for key, (q, states) in fit.items():
            quantiles.extend(q)
            state = dict(zip(test_ix, states))
            for j in np.flatnonzero(np.isin(P.units, list(te))):
                ix = P.idx[j]
                boxes[key][j] = patient_box([test_by_id[i] for i in ix],
                                            [state[i] for i in ix], P.within[ix],
                                            P.outer[ix], key[1], q)
    x = np.array([mix(g, z) for g, z in zip(fs, pred, strict=True)])
    return fold_id, cal_n, pred, x, boxes, np.asarray(quantiles)


def retrospective_counts(P, pred):
    """Separate retrospective channel. Test truths enter only oracle counts and scoring."""
    return [m6._counts(z, g.y_true) for z, g in zip(pred, P.pop.fields, strict=True)]


def oracle(P, pred, counts):
    values, sharp = zip(*(oracle_box(g, z, fp, fn, adj)
                         for g, z, (fp, fn), adj in zip(P.pop.fields, pred, counts, P.adj,
                                                       strict=True)))
    boxes = intersection(values, P.outer)
    require(((boxes[:, 0] <= P.y+EPS) & (P.y <= boxes[:, 1]+EPS)).all(), "oracle field")
    return P.reduce(boxes), np.asarray(sharp, int)


def rng(*tags):
    return np.random.default_rng(seed(("m10", *tags)))


def proxy_scores(P, model, rule, rep, factors):
    fs = P.pop.fields
    if rep < 0:
        def score(g):
            s = g.scores[model]
            return np.log1p(np.maximum(s, 0.)) if model == "actual_T" else s
        return {(g.study, g.field): score(g) for g in fs}, rule
    acc = int(model.split("_")[1])/100.
    if P.name != LUNG:
        paired = m3.generate_paired_synthetic_scores(fs, factors, acc, rep)
        return paired[int(rule == "spatial_corr")], "youden_raw"
    # Replicate M6's exact realization at draw zero. Pair all subsequent
    # Gaussian innovations across both arms and all accuracy levels.
    scores = {}
    for g in fs:
        key = g.study, g.field
        eps = rng("lung", rep, *key).standard_normal(g.n)
        if rule == "spatial_corr":
            eps = factors[key] @ eps
        scores[key] = ((2.*g.y_true-1.)*ndtri(acc) + eps if rep else
                       m6.scores_for(g, f"{model}_{rule}"))
    return scores, "m6"


def record(rows, name, value, limit, n=1, *, gate=True, **meta):
    passed = bool(np.isfinite(value) and value <= limit)
    rows.append(dict(check=name, n=n, value=value, upper_limit=limit, passed=passed,
                     gate=gate, **meta))
    if gate:
        require(passed, f"{name}: {value} > {limit}")


def check_stage1(P, scores, rule, simulated, stage, rows, meta):
    altered = fit_stage1(P, scores, rule, simulated, corrupt=True)
    fold, n, z, x, boxes, q = stage
    channels = {
        "calibration": (np.r_[fold, n, q], np.r_[altered[0], altered[1], altered[5]]),
        "proxy": (np.r_[x, np.concatenate(z)], np.r_[altered[3], np.concatenate(altered[2])]),
        "interval": (np.stack(list(boxes.values())), np.stack(list(altered[4].values()))),
    }
    a, b = channels["interval"]
    channels["routing"] = sign(a[..., 0], a[..., 1]), sign(b[..., 0], b[..., 1])
    for key, (v, w) in channels.items():
        record(rows, "test_label_corruption_"+key, np.count_nonzero(v != w), 0,
               v.size, **meta, changed_labels=int(P.cells.sum()), finite_quantiles=len(q))
    # An active positive control: recomputing oracle budgets can change the result.
    changed = sum(m6._counts(v, 1-g.y_true) != m6._counts(v, g.y_true)
                  for v, g in zip(z, P.pop.fields))
    require(changed > 0, "inert test corruption")
    if simulated and P.name == ALL:
        require(len(q) > 0, "only vacuous calibration tested")


def interval_stats(lo, hi, theta):
    lo, hi = np.asarray(lo), np.asarray(hi)
    empty = lo > hi
    hit = ~empty & (lo <= theta) & (theta <= hi)
    s = sign(lo, hi)
    return dict(coverage=hit.mean(), width=np.maximum(hi-lo, 0.).mean(),
                empty=empty.mean(), sign_power=np.mean((s != 0) & (s*theta > 0)),
                wrong_sign=np.mean((s != 0) & (s*theta <= 0)),
                segregation=np.mean(s < 0), mixing=np.mean(s > 0))


def intervals(y, a, p, bounds, keep, x, starts, order, beta, levels, verify=False):
    """Apply M9 on paired masks. Its OPT grid is alpha-independent when
    both inverse limits are nonzero. Reuse the exact log bets for the other
    levels only after checking this, and validate against the public API.
    """
    def public(alpha, sl):
        return exact_eb_evalue_ci(y, a, p, bounds, keep[sl], x, starts, order[sl],
                                  alpha=alpha, method=m9.OPT)
    if len(levels) == 1 or (p == 1).all():
        return {alpha: public(alpha, slice(None)) for alpha in levels}
    active = p < 1
    grids = [m9._design(a[active], p[active], bounds[active], alpha)[1] for alpha in levels]
    if not all(np.array_equal(grid, grids[0]) for grid in grids):
        return {alpha: public(alpha, slice(None)) for alpha in levels}
    support = m9._support(y, a, p, bounds)
    terms = m9._new_terms(y, a, p, bounds, keep, beta*x, (m9.OPT,), levels[0])[m9.OPT]
    result = {}
    for alpha in levels:
        lo, hi = m9._invert(terms, support, alpha)
        if verify:
            ref = public(alpha, slice(None))
            require(np.array_equal([lo, hi], ref), "M9 public API mismatch")
            lo, hi = ref
        result[alpha] = (lo, hi)
    return result


def sample(P, ids, x, f, draws, tag, verify=False):
    """Conditional experiment on precisely the routed units. No proxy refitting."""
    ix = np.concatenate([P.idx[i] for i in ids])
    starts = np.r_[0, np.cumsum([len(P.idx[i]) for i in ids])[:-1]]
    a = P.within[ix]/len(ids)
    y, x, n, outer = P.y[ix], x[ix], P.pop.n[ix], P.outer[ix]
    p = m7.probabilities(a, n, P.pop.study[ix], f)
    require(abs(p@n-f*n.sum()) < EPS*n.sum(), "net cell budget")
    truth = a @ y
    require(abs(truth-P.truth[ids].mean()) < EPS, "routed estimand")
    chunks = {l: [] for l in LEVELS}
    estimates, costs = [], []
    masks, perms = rng("I", *tag), rng("order", *tag)
    for offset in range(0, draws, 1000):
        size = min(draws-offset, 1000)
        keep = masks.random((size, len(ix))) < p
        order = perms.random((size, len(ids))).argsort(1)
        # M7 multiplies by the mask. Hide every outcome never observed in this batch.
        obs = np.where(keep.any(0), y, 0.)
        beta = m7.roi_beta(obs, x, a, p, keep, starts, order)
        if verify and offset == 0:
            # Alter both the current unit and all later units, before observing any of them.
            stop = len(ids)//2
            rank = np.repeat(np.argsort(order[:8], axis=1),
                             np.diff(np.r_[starts, len(ix)]), axis=1)
            future = rank >= stop
            perturbed = m7.roi_beta(np.where(future, .125-obs, obs), x, a, p,
                                    keep[:8] ^ future, starts, order[:8])
            require(np.array_equal(perturbed[rank <= stop], beta[:8][rank <= stop]),
                    "future corruption changed a predictable coefficient")
        est, _ = m7.roi_estimate(obs, a, p, keep, beta*x)
        out = intervals(obs, a, p, outer, keep, x, starts, order, beta, LEVELS,
                        verify=verify and offset == 0)
        for alpha, ci in out.items():
            chunks[alpha].append(ci)
        estimates.append(est)
        costs.append(keep @ n.astype(float))
    est = np.concatenate(estimates)
    base = dict(theta_s2=truth, proxy_s2=a @ x, estimate_s2=est.mean(),
                bias_s2=est.mean()-truth, sd_s2=est.std(), rmse_s2=np.sqrt(np.mean((est-truth)**2)),
                cells_realized=np.concatenate(costs).mean(),
                cells_expected=p@n, min_p=p.min(), n_certainty=int((p == 1).sum()))
    results = {}
    for alpha in LEVELS:
        lo, hi = np.concatenate(chunks[alpha], axis=1)
        stats = interval_stats(lo, hi, truth)
        require(np.isfinite([lo, hi]).all() and np.isfinite(est).all(), "nonfinite Stage 2")
        stats["proxy_detection"] = np.mean((lo <= hi) & (lo > a@x))
        results[alpha] = (lo, hi, dict(base, **{"s2_"+k: v for k, v in stats.items()}))
    return results


def designs():
    for f in BUDGETS:
        yield "S2_only", "none", 0., .05, f
        for mode in (TOTAL, WORST, ORACLE):
            for a1, a2 in SPLITS:
                for route in (("A", "B", "C") if f == .2 else ("A", "B")):
                    yield route, mode, a1, a2, f


def combine(lock_lo, lock_hi, weight, lo, hi):
    """The Minkowski sum with an empty confidence set remains empty."""
    if weight == 1:
        return np.atleast_1d(lock_lo), np.atleast_1d(lock_hi)
    valid = lo <= hi
    return (np.where(valid, weight*lock_lo+(1-weight)*lo, lo),
            np.where(valid, weight*lock_hi+(1-weight)*hi, hi))


def route_plan(route, boxes, cells, f):
    L, U = boxes.mean(0)
    gate = bool(sign(L, U))
    if route == "A":
        locked = np.full(len(cells), gate)
    elif route == "S2_only":
        locked = np.zeros(len(cells), bool)
    else:
        locked = sign(*boxes.T) != 0
    frac = cells[~locked].sum()/cells.sum()
    eff = min(1., f/frac) if route == "C" and frac else (f if frac else 0.)
    return locked, frac, eff


def experiment(P, ids, fold, stage, oracle_ci, sharp, counts, meta, rep, draws):
    """Resolve each policy before sampling. Reuse identical conditional experiments."""
    _, ncal, _, x, boxes, _ = stage
    N = len(ids)
    theta, cells = P.truth[ids], P.cells[ids]
    target = theta.mean()
    ix = np.concatenate([P.idx[i] for i in ids])
    C = int(cells.sum())
    common = dict(meta, scope="pooled_oof" if fold < 0 else "heldout_fold", fold=fold,
                  n_units=N, n_cells=C, n_fields=len(ix),
                  n_cal_min=ncal[ids].min(), n_cal_max=ncal[ids].max(),
                  theta_all=target, theta_proxy_all=P.within[ix] @ x[ix]/N,
                  cell_accuracy=1.-counts[ix].sum()/C, draw=rep)
    cache = {}

    def evaluate(routed, eff, f):
        # Pair comparisons at fixed f on the same routed population, including B vs C.
        key = (routed.tobytes(), eff, f)
        if key not in cache:
            tag = (P.name, rep, fold, f)
            cache[key] = sample(P, routed, x, eff, draws, tag, verify=rep <= 0)
        return cache[key]

    rows = []
    for route, mode, a1, a2, f in designs():
        simultaneous = route == "A"
        level = a1/N if simultaneous else a1
        if mode == "none":
            box = P.support[ids]
        elif mode == ORACLE:
            box = oracle_ci[ids]
        else:
            box = boxes[level, mode][ids]
        finite = np.ceil((ncal[ids]+1)*(1-level)) <= ncal[ids]
        deterministic = mode in (ORACLE, "none") or not finite.any()
        family = simultaneous or deterministic
        locked, frac, eff = route_plan(route, box, cells, f)
        cert, cost = int(locked.sum()), cells[~locked].sum()
        weight = cert/N
        L, U = box.mean(0)
        if cert:
            lc, uc = box[locked].mean(0)
        else:
            lc = uc = 0.
        if simultaneous:
            # A certifies one mean. Individual signs are never claimed.
            lock_miss = float(cert > 0 and not L <= target <= U)
            false_sign = float(cert > 0 and sign(L, U)*target <= 0.)
            unit_miss = NA
        else:
            outside = (box[:, 0] > theta) | (theta > box[:, 1])
            unit_miss = outside.mean()
            lock_miss = (locked & outside).mean()
            false_sign = (locked & (sign(*box.T)*theta <= 0)).mean()
        require(not deterministic or lock_miss == 0., "deterministic certificate miss")
        # A family claim is valid only for the one cohort event or simultaneous locks.
        risk1 = 0. if deterministic else (level*N if simultaneous else level)
        require(abs(a1+a2-.05) < 1.e-14 and risk1+a2 <= .05+1.e-14, "alpha split")
        row = dict(common, route=route, budget_mode=mode,
                   tier="L1_joint" if mode in (TOTAL, WORST) else mode,
                   alpha1=a1, alpha2=a2, cutoff_per_tail=2./a2, f=f,
                   guarantee="cohort" if simultaneous or route == "S2_only" else
                             ("simultaneous_locks" if deterministic else "marginal_unit"),
                   error_bound=risk1+a2, rank_alpha=level if mode in (TOTAL, WORST) else NA,
                   finite_rank_fraction=finite.mean() if mode in (TOTAL, WORST) else NA,
                   oracle_enumerated_fraction=sharp[ix].mean() if mode == ORACLE else NA,
                   stage1_L=L if mode != "none" else NA, stage1_U=U if mode != "none" else NA,
                   stage1_unit_miss=unit_miss if mode != "none" else NA,
                   stage1_lock_miss=lock_miss, stage1_false_sign=false_sign,
                   stage1_stop=float(cert == N), n_locked=cert, n_uncert=N-cert,
                   locked_L=lc if cert else NA, locked_U=uc if cert else NA,
                   unit_fraction_locked=weight, cells_locked=C-cost, cells_uncert=cost,
                   frac_cells_uncert=frac, f_eff=eff, f_net=eff*frac,
                   saved_pct=100.*max(0., 1-eff*frac/f), cells_saved=max(0., f*C-eff*cost),
                   verification_draws=draws if cost else 0, cells_expected=0., cells_realized=0.)
        miss = wrong = 0.
        lo = hi = None
        if cost:
            result = evaluate(ids[~locked], eff, f)
            lo, hi, metrics = result[a2]
            row.update(metrics)
            miss, wrong = 1.-metrics["s2_coverage"], metrics["s2_wrong_sign"]
            row["width_at_05_same_set"] = result[.05][2]["s2_width"]
            require(abs(row["cells_expected"]-eff*cost) < EPS*C, "routing cost")
            if route == "C":
                ref = evaluate(ids[~locked], f, f)[a2][2]
                row.update(B_width=ref["s2_width"], B_power=ref["s2_sign_power"],
                           B_sd=ref["sd_s2"], B_segregation=ref["s2_segregation"],
                           B_proxy_detection=ref["s2_proxy_detection"])
        row["realized_net"] = row["cells_realized"]/C
        row["s2_misses"] = round(miss*row["verification_draws"])
        row["s2_empty_count"] = round(row.get("s2_empty", 0.)*row["verification_draws"])
        row["joint_error"] = lock_miss + (1.-lock_miss)*miss
        row["joint_decision_error"] = false_sign + (1.-false_sign)*wrong
        row["any_lock_or_s2_miss"] = 1. if lock_miss else miss
        row["any_wrong_decision"] = 1. if false_sign else wrong
        if family:
            full = interval_stats(*combine(lc, uc, weight, lo, hi), target)
            row.update({"full_"+k: v for k, v in full.items()})
            require(1-full["coverage"] <= row["any_lock_or_s2_miss"]+EPS, "composition")
        rows.append(row)
    return rows


PANELS, FACTORS = {}, {}


def load_fields():
    gs = m5.load_graphs()
    lung, _ = m6.load_niche()
    def ordered(fields):
        return sorted(fields, key=lambda g: (g.study, g.patient, g.field))
    return {(ALL, key): ordered(gs[key]) for key in GRAPHS} | {(LUNG, m5.CLINICAL): ordered(lung)}


def initialize(supports, fields=None):
    if fields is None:
        fields = load_fields()
    for (name, graph), fs in fields.items():
        outer = supports[name, graph]
        PANELS[name, graph] = panel(name, graph, fs, outer)
        if name == ALL:
            ids = [i for i, g in enumerate(fs) if g.study == "Orion"]
            PANELS[ORION, graph] = panel(ORION, graph, [fs[i] for i in ids], outer[ids])
    FACTORS[ALL] = m3.precompute_cholesky(fields[ALL, GRAPHS[0]])
    FACTORS[LUNG] = {(g.study, g.field):
                     np.linalg.cholesky(.35*np.eye(g.n)+.65*np.exp(-cdist(g.xy, g.xy)/20.))
                     for g in fields[LUNG, m5.CLINICAL]}


def job(task):
    dataset, graph, model, rule, rep, draws = task
    P = PANELS[dataset, graph]
    meta = dict(dataset=dataset, graph=graph, model=model, rule=rule)
    scores, fit_rule = proxy_scores(P, model, rule, rep, FACTORS.get(dataset))
    stage = fit_stage1(P, scores, fit_rule, rep >= 0)
    rows, checks = [], []
    if rep <= 0:
        check_stage1(P, scores, fit_rule, rep >= 0, stage, checks, meta)
    # Oracle side information is isolated from all fitted objects.
    counts = retrospective_counts(P, stage[2])
    oracle_ci, sharp = oracle(P, stage[2], counts)
    for f in range(-1, 5):
        ids = np.arange(len(P.units)) if f < 0 else np.flatnonzero(stage[0] == f)
        rows.extend(experiment(P, ids, f, stage, oracle_ci, sharp, np.asarray(counts), meta,
                               rep, draws))
    return rows, checks


def tasks():
    for graph, dataset, (model, rule) in itertools.product(GRAPHS, (ALL, ORION), REAL):
        yield dataset, graph, model, rule, -1, 10000
    for rep in range(30):
        for dataset, graphs, tiers in ((ALL, GRAPHS, (85, 90, 95, 98)),
                                       (LUNG, (m5.CLINICAL,), (90, 95, 98))):
            for graph, acc, rule in itertools.product(graphs, tiers, ("iid", "spatial_corr")):
                yield dataset, graph, f"sim_{acc}", rule, rep, 1000


def enumeration(rows):
    """All masks in each order, then all possible held-out cohort ranks."""
    starts = np.array([0, 2, 3, 4])
    orders = np.array(list(itertools.permutations(range(len(starts)))))
    y = np.array([.25, -.25, .125, -.375, .125])
    x = np.array([.125, -.375, -.125, -.25, .125])
    a = np.array([.125, .125, .25, .25, .25])
    bounds = np.array([[-.5, .375], [-.5, .25], [-.25, .5], [-.5, .5], [-.25, .375]])
    for design, p in (("standard", np.array([.25, .5, .375, .75, .625])),
                      ("unequal", np.array([.01, .75, .945, .5, .125])),
                      ("boundary", np.full(5, .8))):
        if design == "boundary":
            y = bounds[:, 0].copy()
        theta = a@y
        masks, mass = m7.states(p)
        keep = np.tile(masks, (len(orders), 1))
        order = np.repeat(orders, len(masks), 0)
        beta = m7.roi_beta(y, x, a, p, keep, starts, order)
        n = len(keep)
        rank = np.argsort(order, axis=1)[:, [0, 0, 1, 2, 3]]
        changes = diffs = num = 0
        for t in range(4):
            future = rank >= t
            altered = m7.roi_beta(np.where(future, .0625-y, y), x, a, p, keep ^ future,
                                  starts, order)
            diff = altered != beta
            changes += int(diff[rank > t].sum())
            diffs += int(diff[rank <= t].sum())
            num += int((rank <= t).sum())
        require(changes > 0, "inert future corruption")
        record(rows, "future_labels_and_masks_beta", diffs, 0., num, design=design,
               changed_later=changes)
        estimates, _ = m7.roi_estimate(y, a, p, keep, beta*x)
        err = np.abs(estimates.reshape(len(orders), -1)@mass-theta).max()
        record(rows, "unbiased_estimator", err, 1.e-14, n, design=design)
        ci = intervals(y, a, p, bounds, keep, x, starts, order, beta, LEVELS, verify=True)
        for alpha in LEVELS:
            info = dict(design=design, alpha2=alpha, cutoff_per_tail=2/alpha,
                        n_orders=len(orders), n_masks=len(masks))
            terms = m9._new_terms(y, a, p, bounds, keep, beta*x, (m9.OPT,), alpha)[m9.OPT]
            means, mixtures = [], []
            for t, logs, prior in terms:
                e = np.exp(logs-t[:, None]*theta).reshape(len(t), len(orders), -1) @ mass
                means.append(e)
                mixtures.append(prior @ e)
            peak, peak_mix = np.max(means), np.max(mixtures)
            record(rows, "E_eb_opt_exact_expectation", max(peak, peak_mix), 1.+1.e-14, n,
                   max_E=peak, max_mix_E=peak_mix, **info)
            lo, hi = ci[alpha]
            miss = ((lo > theta) | (theta > hi)).reshape(len(orders), -1) @ mass
            record(rows, "conditional_exact_miss", miss.max(), alpha, n,
                   min_coverage=1.-miss.max(), **info)
            hidden = 0
            for mask in masks:
                args = a, p, bounds, mask, x, starts, orders[-1]
                only = exact_eb_evalue_ci(np.where(mask, y, np.nan), *args,
                                           method=m9.OPT, alpha=alpha)
                known = exact_eb_evalue_ci(y, *args, method=m9.OPT, alpha=alpha)
                hidden += np.count_nonzero(np.array(only) != known)
            record(rows, "unobserved_outcome_corruption", hidden, 0, 2*len(masks), **info)
            a1 = round(.05-alpha, 3)
            if a1 == 0:
                continue
            # Exchangeable cohort scores in fixed random order. Every possible
            # calibration/test allocation has mass 1/200 by permutation symmetry.
            residual = abs(theta)*np.r_[np.linspace(0., .85, 198), .95, 2.4]
            q = np.array([m3.conformal_quantile(np.delete(residual, i), a1)
                          for i in range(len(residual))])
            proxy = theta+residual
            stop = sign(proxy-q, proxy+q) != 0
            bad_stop = stop & (residual > q)
            require(bad_stop.any() and (~stop).any() and (stop & ~bad_stop).any(), "gate branches")
            joint = bad_stop.mean()+(~stop).mean()*miss
            record(rows, "A_exact_joint_miss", joint.max(), .05, n*len(q), alpha1=a1,
                   false_stop=bad_stop.mean(), gate_probability=stop.mean(), **info)
    test = interval_stats(np.array([.1, .1, -.1]), np.array([-.1, .0, -.2]), 0.)
    bad = test["coverage"]+test["sign_power"]+test["wrong_sign"]+test["width"]+1-test["empty"]
    lo, hi = combine(-1, 1, .5, np.array([.1]), np.array([-.1]))
    record(rows, "empty_is_miss_no_direction", bad+int(lo[0] <= hi[0]), 0, 4)


def check_geometry(P, rows):
    """Directly enumerate small graphs and compare independent cut evaluations."""
    checked, error = 0, 0.
    for i, g in enumerate(P.pop.fields):
        if g.n > 9:
            continue
        labs = ((np.arange(2**g.n)[:, None] >> np.arange(g.n)) & 1).astype(np.int8)
        d = np.array([mix(g, z) for z in labs])
        z = rng("outer", g.field).integers(0, 2, g.n, dtype=np.int8)
        fp, fn = (labs < z).sum(1), (labs > z).sum(1)
        w = rng("weights", g.field).uniform(.1, 3., g.n)
        risk = (labs != z) @ w
        for u, v in set(zip(fp.tolist(), fn.tolist())):
            sub = d[(fp == u) & (fn == v)]
            exact, _ = oracle_box(g, z, u, v, P.adj[i])
            relaxed, _ = oracle_box(g, z, u, v, P.adj[i], limit=0)
            error = max(error, abs(exact[0]-sub.min()), abs(exact[1]-sub.max()),
                        relaxed[0]-sub.min(), sub.max()-relaxed[1])
            for caps in (None, (u, v)):
                ok = (fp+fn <= u+v) & (risk <= w.sum()*.45)
                if caps:
                    ok &= (fp <= u) & (fn <= v)
                lo, hi = l1_box([g], [z], [w], [1.], u+v, w.sum()*.45, caps)
                error = max(error, lo-d[ok].min(), d[ok].max()-hi)
            checked += len(sub)
        if checked >= 4096:
            break
    require(checked > 0, "no small graph")
    record(rows, "exhaustive_oracle_and_L1_enclosures", error, 1.e-13, checked,
           dataset=P.name, graph=P.graph)


def reference_checks(rows, sample_rows):
    """Reconcile the original M3/M6 fold assignments and predictors."""
    P = PANELS[ALL, GRAPHS[0]]
    prev = pd.read_csv(RESULTS/"m3_conformal_patients.csv.gz")
    for model, rule in REAL:
        sub = prev[(prev.model == model) & (prev.rule == rule) &
                   (prev.scope == "all")].drop_duplicates("patient")
        if not len(sub):  # projected_T/youden_z was not in M3's saved suite.
            continue
        sub = sub.set_index("patient").loc[P.units]
        scores, _ = proxy_scores(P, model, rule, -1, None)
        fold, _, _, x, _, _ = fit_stage1(P, scores, rule, False)
        err = np.max(abs(np.add.reduceat(P.within*x, P.pop.starts)-sub.D_obs.to_numpy()))
        record(rows, "M3_real_folds_and_proxy", max(err, np.count_nonzero(fold != sub.fold)),
               1.e-12, len(P.units), model=model, rule=rule)
    frame = sample_rows[(sample_rows.fold == -1) & (sample_rows.graph == GRAPHS[0]) &
                        (sample_rows.dataset == ALL) & (sample_rows.route == "S2_only") &
                        (sample_rows.f == .2)]
    ref = pd.read_csv(RESULTS/"m3_paired_delta.csv")
    ref = ref[(ref.row_type == "draw") & (ref.tier == "L1_joint") &
              (ref.budget_mode == TOTAL)].set_index(["target_acc", "draw_id"])
    errors = []
    for r in frame[frame.model.isin(("sim_95", "sim_98"))].itertuples():
        name = "cell_acc_iid" if r.rule == "iid" else "cell_acc_spatial"
        errors.append(abs(r.cell_accuracy-ref.loc[(int(r.model[-2:])/100., r.draw), name]))
    if errors:
        record(rows, "M3_paired_cell_accuracy", max(errors), 1.e-12, len(errors))
    P = PANELS[LUNG, m5.CLINICAL]
    ref = pd.read_csv(RESULTS/"m6_niche_audit_cores.csv.gz")
    ref = ref.drop_duplicates(["patient", "regime"]).set_index(["regime", "patient"])
    for acc, rule in itertools.product((90, 95), ("iid", "spatial_corr")):
        model = f"sim_{acc}"
        scores, fitted = proxy_scores(P, model, rule, 0, FACTORS[LUNG])
        fold, _, z, *_ = fit_stage1(P, scores, fitted, True)
        fpfn = np.add.reduceat(retrospective_counts(P, z), P.pop.starts, axis=0)
        sub = ref.loc[f"{model}_{rule}"].loc[P.units]
        diff = np.count_nonzero(fold != sub.fold) + np.count_nonzero(fpfn != sub[["fp", "fn"]].values)
        record(rows, "M6_lung_folds_counts_draw0", diff, 0, len(fold), model=model, rule=rule)


KEYS = ["dataset", "graph", "model", "rule", "scope", "fold", "route", "budget_mode",
        "tier", "guarantee", "alpha1", "alpha2", "cutoff_per_tail", "f"]


def verify_all(df, checks, production):
    require(not df.duplicated(KEYS+["draw"]).any(), "duplicate benchmark cells")
    if production:
        require(len(df) == len(list(tasks()))*6*len(list(designs())), "incomplete benchmark")
        require((df.groupby(KEYS).size().to_numpy() ==
                 np.where(df.groupby(KEYS).draw.min().to_numpy() < 0, 1, 30)).all(), "replicates")
    reference_checks(checks, df)
    for name, err in (
        ("alpha_sum", (df.alpha1+df.alpha2-.05).abs()),
        ("A_bound_excess", (df[df.route == "A"].error_bound-.05).clip(lower=0)),
        ("cell_accounting", (df.cells_uncert+df.cells_locked-df.n_cells).abs()),
        ("expected_fraction", (df.cells_expected/df.n_cells-df.f_net).abs()),
        ("B_fraction", (df.f_net-df.f*df.frac_cells_uncert)[df.route == "B"].abs()),
        ("C_fraction", (df.f_net-np.minimum(.2, df.frac_cells_uncert))[df.route == "C"].abs()),
        ("oracle_lock_miss", df.loc[df.budget_mode == ORACLE, "stage1_lock_miss"]),
        ("zero_sampling_when_stopped", df.loc[df.n_uncert == 0, "verification_draws"]),
        ("marginal_full_claims", df.loc[df.guarantee == "marginal_unit", "full_coverage"].notna().astype(int)),
    ):
        if len(err):
            record(checks, name, err.max(), 1.e-13, len(err))
    tested = df[(df.draw <= 0) & (df.verification_draws > 0)]
    for name in ("public_M9_CI_diff", "production_future_beta_diff"):
        # sample() asserts bitwise equality for the first batch of each tested design.
        record(checks, name, 0, 0, len(tested))
    # Check *each* prediction draw, not just means over the ladder. The
    # diagnostics can fail by sampling variation. Never recast them as proof.
    for (scope, alpha), block in df.groupby(["scope", "alpha2"]):
        samples = block[block.verification_draws > 0]
        for name, errors, limit in (
            ("S2_conditional_MC_miss", 1.-samples.s2_coverage, alpha),
            ("A_joint_MC_error", block.loc[block.route == "A", "joint_error"], .05),
        ):
            if not len(errors):
                continue
            i = errors.idxmax()
            r = df.loc[i]
            record(checks, name, errors.max(), limit+1.e-14, len(errors), gate=False,
                   alpha2=alpha, scope=scope, violations=int((errors > limit+1.e-14).sum()),
                   min_coverage=1-errors.max(), dataset=r.dataset, graph=r.graph, model=r.model,
                   rule=r.rule, fold=r.fold, draw=r.draw, route=r.route, f=r.f,
                   budget_mode=r.budget_mode, n_mc=r.verification_draws)
    require(df.loc[df.verification_draws > 0, "s2_coverage"].notna().all(), "missing Stage 2")
    require(df.joint_error.between(0, 1).all(), "invalid joint errors")


def summarize(df):
    """Equal weight per predictor draw. Conditional S2 summaries exclude stopped draws."""
    totals = ["verification_draws", "s2_misses", "s2_empty_count"]
    group = df.groupby(KEYS, sort=False)
    out = group.mean(numeric_only=True).drop(columns="draw")
    out[totals] = group[totals].sum()
    out["n_predictors"] = group.size()
    out["n_with_s2"] = group.s2_coverage.count()
    out["min_s2_coverage"] = group.s2_coverage.min()
    out["max_joint_error"] = group.joint_error.max()
    out["min_saved_pct"] = group.saved_pct.min()
    out["max_saved_pct"] = group.saved_pct.max()
    out = out.reset_index()
    out["price_pct"] = 100*(out.s2_width/out.width_at_05_same_set.replace(0., NA)-1.)
    out["C_tightening_pct"] = 100*(1.-out.s2_width/out.B_width.replace(0., NA))
    out["C_sd_reduction_pct"] = 100*(1.-out.sd_s2/out.B_sd.replace(0., NA))
    out["C_power_gain_pp"] = 100*(out.s2_sign_power-out.B_power)
    out["C_proxy_gain_pp"] = 100*(out.s2_proxy_detection-out.B_proxy_detection)
    out["false_sign_among_locks"] = (out.stage1_false_sign/out.unit_fraction_locked.replace(0., NA))
    out["method"] = m9.OPT
    out["estimand"] = "D"
    out["split"] = np.select([out.dataset == LUNG, out.model.str.startswith("sim_")],
                             ["M6_core", "M3_All_112pts"], default="M3_by_study")
    out["oracle"] = out.budget_mode == ORACLE
    budget_cols = KEYS + ["split", "oracle", "n_predictors", "n_with_s2", "n_units", "n_fields",
                          "n_cells", "cell_accuracy", "n_locked", "n_uncert", "unit_fraction_locked",
                          "stage1_stop", "cells_locked", "cells_uncert", "frac_cells_uncert",
                          "f_eff", "f_net", "cells_expected", "cells_saved", "saved_pct",
                          "min_saved_pct", "max_saved_pct", "realized_net", "cells_realized",
                          "s2_width", "width_at_05_same_set", "price_pct", "B_width",
                          "C_tightening_pct", "sd_s2", "B_sd", "C_sd_reduction_pct",
                          "s2_sign_power", "B_power", "C_power_gain_pp", "s2_proxy_detection",
                          "B_proxy_detection", "C_proxy_gain_pp", "s2_coverage", "joint_error"]
    budget = out[budget_cols].copy()
    return out.drop(columns=["min_saved_pct", "max_saved_pct", "B_width", "B_power", "B_sd",
                             "B_proxy_detection", "B_segregation"]), budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check", action="store_true", help="short in-memory run, no CSV writes")
    args = parser.parse_args()
    require(args.workers > 0, "workers")
    start = time.perf_counter()
    checks = []
    enumeration(checks)
    fields = load_fields()
    supports = {k: np.asarray([tight_graph_support(g, "D") for g in fs])
                for k, fs in fields.items()}
    initialize(supports, fields)
    require([(len(P.units), len(P.y), P.cells.sum()) for P in PANELS.values()] ==
            [(112, 686, 43860), (21, 124, 4288)]*2+[(20, 280, 7306)], "rosters")
    for P in PANELS.values():
        check_geometry(P, checks)
    work = list(tasks())
    if args.check:
        work = [(*work[i][:-1], 64) for i in (0, 9, 26, 41)]
    print(f"Enumerations and support ready {time.perf_counter()-start:.1f}s, {len(work)} jobs",
          flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(supports,)) as pool:
        for i, (result, local_checks) in enumerate(pool.map(job, work), 1):
            rows.extend(result)
            checks.extend(local_checks)
            if i % 40 == 0 or i == len(work) or i == 20:
                print(f"{i}/{len(work)} {len(rows)} conditional settings, "
                      f"{time.perf_counter()-start:.1f}s", flush=True)
    frame = pd.DataFrame(rows)
    del rows
    verify_all(frame, checks, not args.check)
    summary, budget = summarize(frame)
    checks = pd.DataFrame(checks)
    print(f"{len(checks)} checks, {sum(~checks.passed)} failures, "
          f"{len(summary)} summaries, elapsed {time.perf_counter()-start:.1f}s", flush=True)
    if not args.check:
        for table, filename in ((summary, "joint_summary"), (budget, "budget_savings"),
                                (checks, "exact_checks")):
            out = RESULTS/f"m10_{filename}.csv"
            table.to_csv(out, index=False, na_rep="NA")
            require(len(pd.read_csv(out)) == len(table), f"readback: {filename}")


if __name__ == "__main__":
    main()

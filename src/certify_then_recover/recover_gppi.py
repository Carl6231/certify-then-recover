"""M7. Design-based recovery on fixed populations of fields.

All probabilities and e-value grids are frozen before the sampling draws.
The primary prior is a point mass at 0.9 of each one-sided limit, mixed
equally over zero and learned controls for GPPI. Verification also evaluates
a uniform seven-scale prior on the same draws, without selecting on power.
MC uncertainty here is sampling uncertainty conditional on these tissues.
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time

LAUNCH = time.perf_counter()
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtri

from certify_then_recover import active_audit
from certify_then_recover import identification as ident
from certify_then_recover import multigraph_msight as m5
from certify_then_recover.stats_utils import RESULTS, patient_weights, seed

ALL, ORION, LUNG = "All_112pts", "Orion_21pts", "Lung_20cores"
D, CONTACT = "D", "mSIGHT_Delta_T_to_B"
VIRTUAL, NODE, NPPI, TILE, HT, GPPI = (
    "virtual_stain_only", "isolated_node_HT", "isolated_node_PPI",
    "micro_patch_HT", "coupled_HT_no_AI", "coupled_GPPI")
BUDGETS = (.10, .20, .30)
REAL = (("vm_CD3", "half_count"), ("vm_CD3", "youden_z"),
        ("projected_T", "half_count"), ("actual_T", "youden_raw"))
MSIGHT = (("vm_CD3", "top_k"), REAL[1], REAL[0], REAL[-1])
SIM = tuple((f"sim_{acc}", err) for acc in (90, 95) for err in ("iid", "spatial_corr"))
PURE = ("none", "design_only")
REPS = 30
PRIMARY = np.array([.90])
SEVEN = np.geomspace(.02, .90, 7)
Z95, THRESHOLD = 1.959964, 40.
NA = np.nan
NO_PAIRS = "NA: nonlinear contact requires complete neighborhoods"
ADAPTIVE = "predictable beta, fixed-control moments only here, unconditional variance by MC"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def rng(*tags):
    return np.random.default_rng(seed(("m7", *tags)))


def probabilities(a, n, strata, f):
    """Water filling separately in each study (each unit for secondary analyses)."""
    _require(0 < f <= 1 and np.all(a > 0) and np.all(n > 0), "invalid cost design")
    p = np.ones_like(a, float)
    for s in np.unique(strata):
        idx = strata == s
        size = n[idx]
        target = f * size.sum()
        rate = a[idx] / np.sqrt(size)
        lo, hi = 0., 1. / rate.min()
        for _ in range(80):
            mid = (lo + hi) / 2
            if mid == lo or mid == hi:
                break
            if np.minimum(mid * rate, 1.) @ size < target:
                lo = mid
            else:
                hi = mid
        p[idx] = np.minimum(hi * rate, 1.) if f < 1 else 1.
        _require(abs(p[idx] @ size - target) <= 8e-15 * size.sum(), f"budget mismatch {s}")
    _require(np.all((p > 0) & (p <= 1)), "invalid inclusion probability")
    return p


def support(g, estimand):
    """Only graph geometry enters either support."""
    n = g.n
    if estimand == D:
        N = n * (n - 1) // 2
        cap = 1. - g.m / N
        return -min((n*n // 4) / N, cap), min(1. - 2./n, cap)
    mu = m5._nulls(g)[1:n]
    reach = np.minimum(1., np.count_nonzero(g.degree) / np.arange(1, n))
    return -mu.max(), max(0., (reach - mu).max())


def node_components(g, labels):
    """Columns are truth then proxies. Return D and the two Gram coefficients.

    With e_i = I_i/p - 1, HT - D = sum A_i e_i + sum b_ij e_i e_j.
    Distinct centered monomials are orthogonal. Their variances are rho and
    rho^2, so the pair-square multiplier is 2*rho + rho^2 = p^-2 - 1.
    Count unlike nonedges by subtraction, without materializing all pairs.
    """
    n, m = g.n, g.m
    N = n * (n - 1) // 2
    u, v = g.edges_u, g.edges_v
    cut = labels[u] != labels[v]
    h = cut.sum(0)
    k = labels.sum(0, dtype=np.int64)
    deg = np.zeros(labels.shape, float)
    np.add.at(deg, u, cut)
    np.add.at(deg, v, cut)
    A = deg/m - np.where(labels, n-k, k)/N
    # Differences in both labelings require opposite joint (Y,X) patterns.
    both = labels[labels[:, 0] == 1].sum(0, dtype=np.int64)
    unlike_both = both*(n-k[0]-k+both) + (k[0]-both)*(k-both)
    edge_both = cut[cut[:, 0]].sum(0)
    def pair(edges, pairs):
        return edges*(1/m - 1/N)**2 + (pairs-edges)/N**2
    var = np.stack(((A*A).sum(0), pair(h, k*(n-k))))
    cov = np.stack((A[:, 0] @ A, pair(edge_both, unlike_both)))
    return h/m - k*(n-k)/N, var, cov


def node_ht(g, labels, keep, p):
    """Same Bernoulli cells in all columns. O(n+m) per draw and labeling."""
    u, v = g.edges_u, g.edges_v
    # All counts are small integers exactly representable in float32.
    k = (keep @ labels.astype(np.float32)).astype(float)
    h = ((keep[:, u] & keep[:, v]) @ (labels[u] != labels[v]).astype(np.float32)).astype(float)
    b = keep.sum(1)[:, None] - k
    return (h/g.m - k*b/(g.n*(g.n-1)//2)) / p**2


@dataclass
class Tiles:
    ids: np.ndarray
    within: np.ndarray
    cross: np.ndarray
    sizes: np.ndarray

    def components(self):
        # Each within term has one inclusion indicator. Each cross term has
        # two. Its linear part contributes once at each endpoint tile.
        A = self.within + self.cross.sum(0) + self.cross.sum(1)
        return np.array([A @ A, np.sum(self.cross**2)])

    def estimate(self, keep, p):
        return (keep @ self.within)/p + np.sum((keep @ self.cross)*keep, axis=1)/p**2


def tile_design(g):
    grid = np.floor((g.xy - g.xy.min(axis=0)) / 40.).astype(int)
    _, ids = np.unique(grid, axis=0, return_inverse=True)
    ids = ids.ravel()
    sizes = np.bincount(ids)
    B = len(sizes)
    k = np.bincount(ids, weights=g.y_true, minlength=B)
    unlike = np.outer(k, sizes-k)
    u, v = g.edges_u, g.edges_v
    cut = g.y_true[u] != g.y_true[v]
    i, j = ids[u[cut]], ids[v[cut]]
    counts = np.bincount(i*B+j, minlength=B*B).reshape(B, B)
    R = counts/g.m - unlike/(g.n*(g.n-1)//2)
    return Tiles(ids, np.diag(R), np.triu(R + R.T, 1), sizes)


def forward(num, den, ridge, starts, order):
    """Exclusive prefix in the randomized order. Never subtract the current unit."""
    def previous(z):
        by_unit = np.add.reduceat(z, starts, axis=1)
        perm = np.take_along_axis(by_unit, order[:, :-1], axis=1)
        lag = np.zeros_like(by_unit)
        np.cumsum(perm, axis=1, out=lag[:, 1:])
        np.put_along_axis(by_unit, order, lag, axis=1)
        return by_unit
    coef = np.clip(previous(num)/(ridge + previous(den)), 0., 1.)
    return np.repeat(coef, np.diff(np.r_[starts, num.shape[1]]), axis=1)


def _observed_y(y, keep):
    """Preserve field indices when unverified outcomes are recorded as NaN."""
    y = np.asarray(y)
    finite = np.isfinite(y)
    if finite.all():
        return y
    _require(not np.any(keep & ~finite), "nonfinite verified outcome")
    observed = np.zeros_like(y)
    observed[finite] = y[finite]
    return observed


def roi_beta(y, x, a, p, keep, starts, order):
    y = _observed_y(y, keep)
    v = a*a*(1-p)/p
    ridge = max(np.max(v*x*x), 1e-12)
    return forward(keep*(v*x*y/p), keep*(v*x*x/p), ridge, starts, order)


def node_beta(yhat, z, a, var_x, starts, order):
    # E[Z Yhat] = Cov(Xhat,Yhat). Only previously observed HT values enter.
    ridge = max(np.max(a*a*var_x), 1e-12)
    return forward(a*a*z*yhat, a*a*z*z, ridge, starts, order)


def roi_estimate(y, a, p, keep, b):
    y = _observed_y(y, keep)
    exact = p == 1
    _require(keep[:, exact].all(), "certainty field omitted")
    use = ~exact
    q, w = p[use], a[use]
    resid = y[use] - b[:, use]
    estimate = a[exact] @ y[exact] + np.sum(
        w*b[:, use] + keep[:, use]*(w/q)*resid, axis=1)
    variance = np.sum(keep[:, use]*((1-q)*(w/q)**2)*resid**2, axis=1)
    return estimate, variance


def population_bounds(a, p, y, bounds):
    fixed = p == 1
    return a[fixed] @ y[fixed] + a[~fixed] @ bounds[~fixed]


def e_terms(a, p, y, bounds, keep, b, x, grid):
    """Return signed slopes and log e-values at theta0=0 for each tail.

    x=0 encodes the no-AI control. At a fixed control (predictable given
    previous units), each observed factor has conditional mean exp(t*a*(Y-b)).
    The baseline cancels b, giving mean one at truth by backward conditioning.
    """
    use = p < 1
    L, U = bounds[use].T
    q, w, control = p[use], a[use], b[:, use]
    baseline = a[~use] @ y[~use] + np.sum(control*w, axis=1)
    draw, field = np.nonzero(keep[:, use])
    diff = w[field]*(y[use][field] - control[draw, field])
    prob = q[field]
    tails = []
    for sign, span in ((1, np.maximum(x[use], 0.) - L), (-1, U - np.minimum(x[use], 0.))):
        active = span > 0
        limit = (np.min(-np.log1p(-q[active]) / (w[active]*span[active]))
                 if active.any() else 1.)
        t = sign * grid * limit
        logs = t[:, None]*baseline
        for row, slope in zip(logs, t):
            h = slope*diff
            # log(1 + expm1(h)/p), with a stable large-positive branch.
            large = h > 40
            factor = np.log1p(np.expm1(np.minimum(h, 40.))/prob)
            if large.any():
                z, r = h[large], prob[large]
                factor[large] = z + np.log1p((r-1)*np.exp(-z)) - np.log(r)
            row += np.bincount(draw, weights=factor, minlength=len(keep))
        _require(np.isfinite(logs).all(), "invalid e-factor")
        tails.append((t, logs))
    return tails


def mixture(zero, learned):
    return [(np.concatenate((t, u)), np.vstack((z, v)))
            for (t, z), (u, v) in zip(zero, learned)]


def invert(terms, bounds):
    """Monotone 95% inversion, including clipping at either support boundary."""
    out = []
    for t, logs in terms:
        lower = t[0] > 0
        left = np.full(logs.shape[1], bounds[0])
        right = np.full_like(left, bounds[1])
        target = math.log(len(t)*THRESHOLD)
        for _ in range(55):
            mid = (left + right)/2
            # Clipping a term already larger than the threshold cannot
            # affect the rejection decision, even for very large slopes.
            reject = np.exp(np.minimum(logs - t[:, None]*mid - target, 1.)).sum(0) > 1.
            move = reject if lower else ~reject
            left = np.where(move, mid, left)
            right = np.where(move, right, mid)
        out.append(left if lower else right)
    return tuple(out)


def states(prob):
    bits = np.array(list(itertools.product((False, True), repeat=len(prob))))
    mass = np.prod(np.where(bits, prob, 1-prob), axis=1)
    return bits, mass


def check(rows, name, error, tol=1e-12, n=1, violations=0):
    error = float(np.max(np.abs(error)))
    rows.append(dict(check=name, n=n, max_abs_error=error, tolerance=tol,
                     violations=violations, passed=error <= tol and not violations))
    _require(rows[-1]["passed"], f"{name} failed: {error=}, {violations=}")


def enumerate_designs():
    rows = []
    xy = np.array([[0, 0], [6, 1], [17, 3], [33, 4], [43, 1], [58, 6], [83, 4]], float)
    u, v, _ = ident.build_edges(xy, d_min=0)
    y = np.array([1, 0, 1, 1, 0, 0, 1], np.int8)
    n = len(y)
    g = SimpleNamespace(n=n, m=len(u), xy=xy, edges_u=u, edges_v=v, y_true=y,
                        degree=np.bincount(np.r_[u, v], minlength=n))
    labels = states(np.full(n, .5))[0].astype(np.int8)
    labels = np.column_stack((y, labels.T))
    truth, var, cov = node_components(g, labels)
    i, j = np.triu_indices(n, 1)
    C = np.zeros((n, n))
    C[u, v] = 1/g.m
    b = (C[i, j] - 1/len(i))[:, None]*(labels[i] != labels[j])
    check(rows, "D_all_labelings", truth-b.sum(0), n=labels.shape[1]-1)
    for name, values in ((D, truth), (CONTACT, np.array([m5.delta_ftb(g, z) for z in labels.T]))):
        lo, hi = support(g, name)
        check(rows, f"small_support_{name}", np.maximum(0, np.maximum(lo-values, values-hi)),
              n=labels.shape[1]-1)
    tiles = tile_design(g)
    for p in (.19, .53, 1.):
        rho = (1-p)/p
        mult = np.array([rho, rho*rho])
        keep, mass = states(np.full(n, p))
        est = node_ht(g, labels, keep, p)
        err = est-truth
        check(rows, f"node_bias_p{p}", mass @ err, n=len(keep))
        check(rows, f"node_variance_p{p}", mass @ (err**2)-mult @ var, n=len(keep))
        check(rows, f"node_covariance_p{p}", mass @ (err[:, :1]*err)-mult @ cov, n=len(keep))
        keep, mass = states(np.full(len(tiles.sizes), p))
        est = tiles.estimate(keep, p)
        left, right = tiles.ids[i], tiles.ids[j]
        pi = np.where(left == right, p, p*p)
        direct = (keep[:, left] & keep[:, right]) @ (b[:, 0]/pi)
        check(rows, f"tile_pair_HT_p{p}", est-direct, n=len(keep))
        check(rows, f"tile_bias_p{p}", mass @ est-truth[0], n=len(keep))
        check(rows, f"tile_variance_p{p}", mass @ (est-truth[0])**2-mult @ tiles.components(),
              n=len(keep))

    # Five sampling fields in three units. Also test a certainty-only unit.
    a = np.array([.15, .17, .33, .13, .22])
    starts = np.array([0, 2, 3])
    for target in (D, CONTACT):
        p = np.array([.21, .65, 1. if target == D else .33, .42, .76])
        keep, mass = states(p)
        keep[:, p == 1] = True  # zero-mass states do not contribute
        scores = truth if target == D else np.array([m5.delta_ftb(g, z) for z in labels.T])
        pos = np.argmax(scores)
        neg = np.argmin(scores)
        Y = scores[[pos, neg, pos, neg, pos]]
        X = scores[[pos, pos, neg, neg, pos]]
        bounds = np.tile(support(g, target), (len(p), 1))
        theta = a @ Y
        zero = np.zeros_like(keep, float)
        base, base_v = roi_estimate(Y, a, p, keep, zero)
        exact = np.sum(a*a*(1-p)/p*Y**2)
        check(rows, f"{target}_roi_bias", mass @ base-theta, n=len(keep))
        check(rows, f"{target}_roi_variance", [mass @ (base-theta)**2-exact,
                                                mass @ base_v-exact], n=len(keep))
        worst = dict(bias=0., Vhat=0., predictability=0., e_zero=0., e_control=0., e_mix=0.)
        for perm in itertools.permutations(range(3)):
            order = np.tile(perm, (len(keep), 1))
            beta = roi_beta(Y, X, a, p, keep, starts, order)
            seen = np.zeros(len(p), bool)
            for unit in perm:
                idx = slice(starts[unit], np.r_[starts, len(p)][unit+1])
                v0 = a*a*(1-p)/p
                w = keep[:, seen]*(v0[seen]/p[seen])
                expected = np.clip((w @ (X[seen]*Y[seen])) /
                                   (max(np.max(v0*X**2), 1e-12) + w @ (X[seen]**2)), 0, 1)
                worst["predictability"] = max(worst["predictability"],
                                              np.max(np.abs(beta[:, idx]-expected[:, None])))
                seen[idx] = True
            control = beta*X
            estimate, vhat = roi_estimate(Y, a, p, keep, control)
            worst["bias"] = max(worst["bias"], abs(mass @ estimate-theta))
            worst["Vhat"] = max(worst["Vhat"], abs(mass @ ((estimate-theta)**2-vhat)))
            for grid in (PRIMARY, SEVEN):
                z = e_terms(a, p, Y, bounds, keep, zero, X*0, grid)
                fit = e_terms(a, p, Y, bounds, keep, control, X, grid)
                for name, terms in (("e_zero", z), ("e_control", fit), ("e_mix", mixture(z, fit))):
                    for t, logs in terms:
                        means = np.exp(logs-t[:, None]*theta) @ mass
                        worst[name] = max(worst[name], abs(means.mean()-1), np.max(abs(means-1)))
        for name, error in worst.items():
            check(rows, f"{target}_forward_{name}", error, 1e-10, len(keep)*6)
    return rows


@dataclass
class Population:
    name: str
    fields: list
    a: np.ndarray
    n: np.ndarray
    study: np.ndarray
    units: np.ndarray
    starts: np.ndarray

    def design(self, f):
        return probabilities(self.a, self.n, self.study, f)


def population(name, fields):
    df = pd.DataFrame([(g.study, g.patient, g.core, g.n) for g in fields],
                      columns=["study", "patient", "core", "n"])
    units = df.core.to_numpy() if name == LUNG else df.patient.to_numpy()
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    G = len(starts)
    _require(len(np.unique(units)) == G, "unit fields must be contiguous")
    if name == LUNG:
        a = 1. / (G*df.groupby("core").core.transform("size").to_numpy())
    else:
        a = patient_weights(df, "patient", "core")/G
    _require(np.max(abs(np.add.reduceat(a, starts)-1/G)) < 1e-13, "unit weights")
    _require(all(g.m > 0 and g.n >= 2 and g.m < 2**24 and
                 np.isin(g.y_true, [0, 1]).all() for g in fields), "invalid graph")
    return Population(name, fields, a, df.n.to_numpy(), df.study.to_numpy(), units, starts)


@dataclass
class Endpoint:
    pop: Population
    graph: str
    estimand: str
    keys: tuple
    labels: list
    values: np.ndarray
    bounds: np.ndarray
    var: np.ndarray | None
    cov: np.ndarray | None
    tiles: list
    tile_var: np.ndarray | None

    @property
    def y(self):
        return self.values[:, 0]

    def node_moments(self, p):
        rho = (1-p)/p
        weights = np.stack((rho, rho**2), axis=1)
        return (np.einsum("wi,wij->wj", weights, self.var),
                np.einsum("wi,wij->wj", weights, self.cov),
                np.sum(weights*self.tile_var, axis=1))


def endpoint(rows, pop, graph, estimand, keys, labels):
    fields = pop.fields
    bounds = np.array([support(g, estimand) for g in fields])
    tiles = []
    var = cov = tv = None
    if estimand == D:
        values, var, cov = map(np.stack, zip(*(node_components(g, z)
                                              for g, z in zip(fields, labels, strict=True))))
        tiles = [tile_design(g) for g in fields]
        tv = np.stack([t.components() for t in tiles])
        direct = [ident.heterotypic_fraction(g, g.y_true) -
                  ident.h_mix(g.n, int(g.y_true.sum())) for g in fields]
        check(rows, f"{pop.name}_{graph}_D_pair_identity", values[:, 0]-direct, n=len(fields))
    else:
        values = np.array([[m5.delta_ftb(g, col) for col in z.T]
                           for g, z in zip(fields, labels, strict=True)])
    gap = np.maximum(0., np.maximum(bounds[:, :1]-values, values-bounds[:, 1:]))
    check(rows, f"{pop.name}_{graph}_{estimand}_support", gap, n=len(fields),
          violations=int((gap.max(1) > 1e-12).sum()))
    return Endpoint(pop, graph, estimand, keys, labels, values, bounds, var, cov, tiles, tv)


def simulated_labels(g):
    """Pair innovations over accuracy and spatial dependence, conditional on tissue."""
    eps = rng("lung_noise", g.core, g.field).standard_normal((g.n, REPS))
    corr = .35*np.eye(g.n) + .65*np.exp(-cdist(g.xy, g.xy)/20)
    spatial = np.linalg.cholesky(corr) @ eps
    columns = [(2.*g.y_true[:, None]-1.)*ndtri(acc) + noise > 0
               for acc in (.9, .95) for noise in (eps, spatial)]
    return np.column_stack((g.y_true, np.stack(columns, axis=2).reshape(g.n, -1))).astype(np.int8)


def load_endpoints(rows):
    graphs = m5.load_graphs()
    folds, preds = m5.verified_predictions(graphs)
    fs = graphs[m5.ANNULUS]
    for g, pred in zip(fs, preds, strict=True):
        s = g.scores["projected_T"]
        _require(np.isfinite(s).all(), f"missing projected_T {g.field}")
        pred["projected_T", "half_count"] = ident.ranked_labels(s, g.n//2, g.ties)
    ids = sorted(range(len(fs)), key=lambda i: (fs[i].study, fs[i].patient, fs[i].field))
    data = []
    for name, subset, counts in ((ALL, ids, (112, 686)),
                                 (ORION, [i for i in ids if fs[i].study == "Orion"], (21, 124))):
        for graph, est, keys in ((m5.ANNULUS, D, REAL), (m5.CLINICAL, D, REAL),
                                 (m5.CLINICAL, CONTACT, MSIGHT)):
            keys = keys if name == ALL else (REAL[-1],)
            pop = population(name, [graphs[graph][i] for i in subset])
            _require((len(pop.starts), len(subset)) == counts, f"{name} cohort mismatch")
            labels = [np.column_stack([fs[i].y_true] + [preds[i][k] for k in keys]) for i in subset]
            data.append(endpoint(rows, pop, graph, est, keys, labels))
    # Match the saved OOF fields as well as the M5 split algorithm under -O.
    ref = pd.read_csv(RESULTS/"m5_multigraph_fields.csv.gz",
                      usecols=["study", "field", "graph", "model", "rule", "test_fold", "D_pred"])
    for ep in data[:2]:
        for j in (1, 3):
            model, rule = ep.keys[j]
            part = ref[(ref.graph == ep.graph) & (ref.model == model) & (ref.rule == rule)]
            part = part.set_index(["study", "field"], verify_integrity=True)
            ordered = part.loc[[(fs[i].study, fs[i].field) for i in ids]]
            _require(np.array_equal(ordered.test_fold, folds[ids]), "M5 OOF fold mismatch")
            check(rows, f"M5_{ep.graph}_{model}_{rule}", ep.values[:, j+1]-ordered.D_pred.to_numpy(),
                  n=len(ids))

    lung, _ = active_audit.load_niche()
    pop = population(LUNG, lung)
    _require((len(pop.starts), len(lung)) == (20, 280), "lung cohort mismatch")
    ep = endpoint(rows, pop, m5.CLINICAL, D, SIM, [simulated_labels(g) for g in lung])
    ref = pd.read_csv(RESULTS/"m6_niche_epit_vs_t.csv")
    truth = ref.loc[(ref.section == "biology") & (ref.graph == "0-20um") &
                    (ref.site == "overall"), "D_true"].item()
    check(rows, "M6_core_equal_D", [pop.a @ ep.y-truth, truth+.15864691470679862], n=280)
    print(f"Lung D={pop.a @ ep.y:.15f}, fields/core={np.diff(np.r_[pop.starts, len(lung)])}")
    return data + [ep]


def settings(ep):
    """One group per predictor, with columns aligned by paired realization."""
    if ep.pop.name == LUNG:
        yield PURE, np.array([], int)
    for j, key in enumerate(ep.keys):
        yield key, np.arange(j+1, ep.values.shape[1], len(ep.keys))


def metadata(ep, f, p, key, cols):
    pop = ep.pop
    rule = key[1]
    source = {"half_count": "label_free", "top_k": "oracle_field_count",
              "youden_raw": "M5_patient_OOF", "youden_z": "M5_patient_OOF",
              "design_only": "none", "iid": "simulated_fixed_zero",
              "spatial_corr": "simulated_fixed_zero"}[rule]
    return dict(dataset=pop.name, graph=ep.graph, estimand=ep.estimand,
                model=key[0], rule=rule, predictor_source=source, f=f,
                n_units=len(pop.starts), n_fields=len(p),
                n_cells=pop.n.sum(), n_certainty=int((p == 1).sum()), min_p=p.min(),
                max_p=p.max(), budget_cells=p @ pop.n, n_predictors=len(cols),
                theta_true=pop.a @ ep.y,
                theta_proxy=(pop.a @ ep.values[:, cols]).mean() if len(cols) else NA)


def ratio(ref, value):
    return ref/value if value > 0 else NA


def exact_efficiency(ep, f):
    """Analytic conditional-on-predictor moments, averaged over paired realizations."""
    pop = ep.pop
    a, p = pop.a, pop.design(f)
    v = a*a*(1-p)/p
    roi = v @ ep.y**2
    node = tile = NA
    if ep.estimand == D:
        var, cov, tile_var = ep.node_moments(p)
        nv, nc = a**2 @ var, a**2 @ cov
        node, tile = nv[0], a**2 @ tile_var
    rows = []
    for key, cols in settings(ep):
        meta = metadata(ep, f, p, key, cols)

        def emit(method, variance, beta=NA, bias=0., mse=None, note="", vx=NA, c=NA):
            if mse is None:
                mse = variance + bias**2
            cost = 0. if method == VIRTUAL else meta["budget_cells"]
            if note == NO_PAIRS:
                cost = NA
            rows.append(dict(**meta, method=method, variance=variance, se=np.sqrt(variance),
                             bias=bias, mse=mse, beta=beta, var_proxy_HT=vx, cov_yx_HT=c,
                             var_eff_vs_node=ratio(node, variance),
                             var_eff_vs_roi=ratio(roi, variance),
                             mse_eff_vs_node=ratio(node, mse), mse_eff_vs_roi=ratio(roi, mse),
                             verification_cells=cost,
                             note=note))

        def control(method, base, vx, c):
            # Oracle chosen separately within each fixed predictor realization.
            beta = np.clip(np.divide(c, vx, out=np.zeros_like(c), where=vx > 0), 0, 1)
            coef = dict(vx=vx.mean(), c=c.mean())
            emit(method, NA, note=ADAPTIVE, **coef)
            emit(method+"_fixed_1", np.maximum(0., base-2*c+vx).mean(), 1., **coef)
            emit(method+"_oracle", np.maximum(0., base-2*beta*c+beta**2*vx).mean(),
                 beta.mean(), note="oracle uses all true labels", **coef)

        if ep.estimand == D:
            emit(NODE, node, 0.)
            emit(TILE, tile, 0.)
            if len(cols):
                control(NPPI, node, nv[cols], nc[cols])
        else:
            for method in (NODE, NPPI, TILE):
                emit(method, NA, bias=NA, note=NO_PAIRS)
        emit(HT, roi, 0.)
        if len(cols):
            X = ep.values[:, cols]
            bias = a @ X - meta["theta_true"]
            emit(VIRTUAL, 0., bias=bias.mean(), mse=np.mean(bias**2),
                 note="zero conditional sampling variance, no verification")
            control(GPPI, roi, v @ (X*X), (v*ep.y) @ X)
    return rows


def sample_pairs(ep, p, cols, draws, tag):
    """Use common cells for true and proxy HT. No pair-square matrix is sampled."""
    nfields = len(p)
    node = np.empty((draws, nfields, len(cols)+1))
    tile = np.empty((draws, nfields))
    cost = np.zeros((2, draws))
    nodes, patches = rng("cell", *tag), rng("tile", *tag)
    idx = np.r_[0, cols]
    for j, (g, z, t) in enumerate(zip(ep.pop.fields, ep.labels, ep.tiles, strict=True)):
        if p[j] == 1.:
            node[:, j] = ep.values[j, idx]
            tile[:, j] = ep.y[j]
            cost += g.n
            continue
        cells = nodes.random((draws, g.n)) < p[j]
        node[:, j] = node_ht(g, z[:, idx], cells, p[j])
        picked = patches.random((draws, len(t.sizes))) < p[j]
        tile[:, j] = t.estimate(picked, p[j])
        cost[0] += cells.sum(1)
        cost[1] += picked @ t.sizes
    return node, tile, cost


@dataclass
class Result:
    estimate: np.ndarray
    cost: np.ndarray
    beta: np.ndarray
    bracket: np.ndarray
    vhat: np.ndarray | None = None
    e_ci: tuple | None = None
    alt_ci: tuple | None = None


def interval_result(y, x, a, p, bounds, keep, cost, beta, zero=None, compare=False):
    control = beta*x
    estimate, vhat = roi_estimate(y, a, p, keep, control)
    v = a*a*(1-p)/p
    bracket = np.sum(v*(y-control)**2, axis=1)
    support0 = population_bounds(a, p, y, bounds)
    terms = []
    ci = []
    for j, grid in enumerate((PRIMARY, SEVEN) if compare else (PRIMARY,)):
        fitted = e_terms(a, p, y, bounds, keep, control, x, grid)
        mixed = fitted if zero is None else mixture(zero[j], fitted)
        terms.append(mixed)
        ci.append(invert(mixed, support0))
    return Result(estimate, cost, beta @ a, bracket, vhat, ci[0], ci[1] if compare else None), terms


def contrasts(ep, key, theta_proxy):
    if ep.pop.name in (LUNG, ORION):
        return "segregation", 0.
    if key[0] in ("vm_CD3", "projected_T"):
        return ("contact" if ep.estimand == CONTACT else "debias"), theta_proxy
    return "none", NA


def metrics(r, truth, kind, threshold):
    """Additive statistics for pooling independent batches, without storing draws."""
    err = r.estimate-truth
    out = dict(count=len(err), error=err.sum(), square=err @ err, beta=r.beta.sum(),
               cells=r.cost.sum(), bracket=r.bracket.sum())
    if r.vhat is not None:
        half = Z95*np.sqrt(r.vhat)
        out["vhat"] = r.vhat.sum()
        for name, ci in (("wald", (r.estimate-half, r.estimate+half)),
                         ("e", r.e_ci), ("seven", r.alt_ci)):
            if ci is None:
                continue
            lo, hi = ci
            out[name+"_coverage"] = np.count_nonzero((lo <= truth) & (truth <= hi))
            out[name+"_width"] = np.sum(np.maximum(hi-lo, 0.))
            out[name+"_empty"] = np.count_nonzero(hi < lo)
            out[name+"_segregation"] = np.count_nonzero((hi < 0) & (lo <= hi))
            if kind != "none":
                detected = hi < threshold if kind == "segregation" else lo > threshold
                out[name+"_power"] = np.count_nonzero(detected & (lo <= hi))
    return out


def accumulate(dest, index, result, truth, kind="none", threshold=NA):
    block = metrics(result, truth, kind, threshold)
    if index not in dest:
        dest[index] = block
    else:
        for k, value in block.items():
            dest[index][k] += value


def summarize(s):
    num = s["count"]
    v = {k:z/num for k, z in s.items()}
    bias, mse = v["error"], v["square"]
    variance = max(0., mse-bias*bias)*num/(num-1) if num > 1 else NA
    se = np.sqrt(variance/num)
    out = dict(n_mc=num, bias=bias, mc_se_bias=se,
               bias_z=bias/se if se > 0 else (0. if bias == 0 else NA),
               variance=variance, se=np.sqrt(variance), mse=mse, rmse=np.sqrt(mse),
               mean_beta=v["beta"], mean_cells=v["cells"],
               mean_predictable_variance=v["bracket"], mean_Vhat=v.get("vhat", NA))
    for name in ("wald", "e", "seven"):
        for stat in ("coverage", "width", "empty", "power", "segregation"):
            out[name+"_"+stat] = v.get(name+"_"+stat, NA)
    return out


def batches(total, reps, chunk=512):
    """All realizations get equal counts in production, within one draw for smoke."""
    offset = 0
    for rep in range(reps):
        remaining = total//reps + int(rep < total % reps)
        while remaining:
            size = min(remaining, chunk)
            yield rep, offset, size
            offset += size
            remaining -= size


def cohort_mc(ep, f, draws, simulation, verify):
    pop = ep.pop
    a, p, y = pop.a, pop.design(f), ep.y
    groups = [(k, c) for k, c in settings(ep)
              if pop.name != LUNG or (k != PURE) == simulation]
    sums = {}
    compare = verify and f == .2 and pop.name in (ALL, LUNG)
    if ep.estimand == D:
        var, cov, tv = ep.node_moments(p)
    for rep, offset, size in batches(draws, REPS if simulation else 1):
        tag = (pop.name, f, "simulation" if simulation else "real", offset)
        cols = np.array([c[rep] for k, c in groups if len(c)], int)
        keep = rng("roi", *tag).random((size, len(y))) < p
        order = rng("order", *tag).random((size, len(pop.starts))).argsort(axis=1)
        cost = keep @ pop.n
        pure, terms = interval_result(y, np.zeros_like(y), a, p, ep.bounds, keep, cost,
                                      np.zeros_like(keep, float), compare=compare)
        truth = a @ y
        zeros = np.zeros(size)
        if ep.estimand == D:
            node, tile, cells = sample_pairs(ep, p, cols, size, tag)
            yn = node[:, :, 0]
            node_result = Result(yn @ a, cells[0], zeros, zeros + a**2 @ var[:, 0])
            patch_result = Result(tile @ a, cells[1], zeros, zeros + a**2 @ tv)
        for j, (key, c) in enumerate(groups):
            kind, threshold = contrasts(ep, key, a @ ep.values[:, c[rep]] if len(c) else NA)
            accumulate(sums, (key, HT), pure, truth, kind, threshold)
            if ep.estimand == D:
                accumulate(sums, (key, NODE), node_result, truth)
                accumulate(sums, (key, TILE), patch_result, truth)
            if not len(c):
                continue
            col = c[rep]
            x = ep.values[:, col]
            virtual = Result(zeros + a @ x, zeros, zeros+NA, zeros)
            accumulate(sums, (key, VIRTUAL), virtual, truth)
            beta = roi_beta(y, x, a, p, keep, pop.starts, order)
            fit, _ = interval_result(y, x, a, p, ep.bounds, keep, cost, beta, terms, compare)
            accumulate(sums, (key, GPPI), fit, truth, kind, threshold)
            # Paired delta-method MCSE for Gate 5. Never use this to move the gate.
            stats = sums[key, GPPI]
            fg, fh = (fit.estimate-truth)**2, (pure.estimate-truth)**2
            for name, value in (("gg", fg @ fg), ("gh", fg @ fh), ("hh", fh @ fh)):
                stats[name] = stats.get(name, 0.) + value
            if ep.estimand == D:
                z = node[:, :, j+1] - x
                beta_n = node_beta(yn, z, a, var[:, col], pop.starts, order)
                bracket = (var[:, 0]-2*beta_n*cov[:, col]+beta_n**2*var[:, col]) @ (a*a)
                nppi = Result((yn-beta_n*z) @ a, cells[0], beta_n @ a, bracket)
                accumulate(sums, (key, NPPI), nppi, truth)
    rows = []
    out = {k:summarize(s) for k, s in sums.items()}
    for key, cols in groups:
        meta = metadata(ep, f, p, key, cols)
        kind, threshold = contrasts(ep, key, meta["theta_proxy"])
        node_ref = out.get((key, NODE), dict(variance=NA, mse=NA))
        roi_ref = out[key, HT]
        for method in ((NODE, TILE, HT) if key == PURE else (VIRTUAL, NODE, NPPI, TILE, HT, GPPI)):
            row = dict(**meta, method=method, direction=kind, threshold=threshold)
            if (key, method) not in out:
                rows.append(dict(**row, n_mc=0, verification_cells=NA, note=NO_PAIRS))
                continue
            s = out[key, method]
            _require(s["n_mc"] == draws, "incomplete sampling draws")
            if method == GPPI and roi_ref["mse"] > 0 and draws > 1:
                sums0 = sums[key, method]
                ratio0 = s["mse"] / roi_ref["mse"]
                ss = sums0["gg"] - 2*ratio0*sums0["gh"] + ratio0**2*sums0["hh"]
                s["mc_se_mse_ratio_to_roi"] = np.sqrt(max(0., ss)/(draws*(draws-1)))/roi_ref["mse"]
            if method == VIRTUAL:
                # Simulation spread across fixed predictors is not design uncertainty.
                s.update(variance=0., se=0., mc_se_bias=0., bias_z=NA)
                if not simulation:
                    s["bias"] = meta["theta_proxy"]-meta["theta_true"]
            for name, ref in (("node", node_ref), ("roi", roi_ref)):
                s["var_eff_vs_"+name] = ratio(ref["variance"], s["variance"])
                s["mse_eff_vs_"+name] = ratio(ref["mse"], s["mse"])
            note = "" if method in (HT, GPPI) else "point only"
            cost = 0. if method == VIRTUAL else meta["budget_cells"]
            rows.append(dict(**row, **s, verification_cells=cost, note=note))
    return rows


def secondary(ep, f, draws=2000):
    """Budget within each eligible patient/core, training only on earlier units."""
    pop = ep.pop
    lung = pop.name == LUNG
    counts = np.diff(np.r_[pop.starts, len(pop.a)])
    idx = np.repeat((counts >= 6) | lung, counts)
    unit = pop.units[idx]
    starts = np.flatnonzero(np.r_[True, unit[1:] != unit[:-1]])
    n, a = pop.n[idx], pop.a[idx]
    a = a / a.sum()
    p = probabilities(a, n, unit, f)
    y, bounds = ep.y[idx], ep.bounds[idx]
    slices = [slice(i, j) for i, j in zip(starts, np.r_[starts[1:], len(y)])]
    proxies = [(key, ep.values[idx][:, cols]) for key, cols in settings(ep)
               if not lung or key == ("sim_95", "iid")]
    results = {}
    for rep, offset, size in batches(draws, REPS if lung else 1, chunk=2000):
        tag = ("secondary", pop.name, f, offset)
        order = rng("order", *tag).random((size, len(starts))).argsort(axis=1)
        keep = rng("roi", *tag).random((size, len(y))) < p
        fits = [(key, X[:, rep], roi_beta(y, X[:, rep], a, p, keep, starts, order))
                for key, X in proxies]
        for sl in slices:
            w = a[sl] / a[sl].sum()
            truth = w @ y[sl]
            uid = unit[sl.start]
            cost = keep[:, sl] @ n[sl]
            pure, terms = interval_result(y[sl], np.zeros_like(w), w, p[sl], bounds[sl],
                                          keep[:, sl], cost, np.zeros((size, len(w))))
            accumulate(results, (uid, PURE, HT), pure, truth)
            for key, x, beta in fits:
                fit, _ = interval_result(y[sl], x[sl], w, p[sl], bounds[sl], keep[:, sl],
                                         cost, beta[:, sl], terms)
                accumulate(results, (uid, key, GPPI), fit, truth)
    rows = []
    for sl in slices:
        uid = unit[sl.start]
        truth = a[sl] @ y[sl] / a[sl].sum()
        for key, method in [(PURE, HT)] + [(k, GPPI) for k, _ in proxies]:
            s = summarize(results[uid, key, method])
            _require(s["n_mc"] == draws, "missing unit draws")
            rows.append(dict(dataset=pop.name, study=pop.study[idx][sl.start], graph=ep.graph,
                             estimand=D, unit="core" if lung else "patient", unit_id=uid,
                             n_eligible=len(starts), n_fields=sl.stop-sl.start, n_cells=n[sl].sum(),
                             n_certainty=int((p[sl] == 1).sum()), expected_cells=p[sl] @ n[sl],
                             f=f, model=key[0], rule=key[1], method=method,
                             D_true=truth, D_true_core=truth if lung else NA,
                             D_true_patient=NA if lung else truth, negative_truth=truth < 0,
                             e_segregation_power=s["e_segregation"],
                             wald_segregation_power=s["wald_segregation"],
                             **{k:v for k, v in s.items() if not k.startswith("seven_")
                                and not k.endswith(("_power", "_segregation"))}))
    return rows


def gate_report(checks, df, verify):
    print("\n" + ("500-draw smoke only" if verify else "Production") + " | falsification gates")
    ok = []
    def gate(k, condition, msg):
        ok.append(bool(condition))
        print(f"Gate {k} {'PASS' if condition else 'FAIL'} | {msg}")

    err = checks.max_abs_error.max()
    gate(1, checks.passed.all() and err <= 1e-10,
         f"max error {err:.3g}, support violations {checks.violations.sum()}, "
         f"max |E_mix-1|={checks.loc[checks.check.str.endswith('e_mix'), 'max_abs_error'].max():.3g}")
    coupled = df[df.method.isin([HT, GPPI])]
    at20 = coupled[coupled.f == .20]
    real = at20[~at20.model.str.startswith("sim_")]
    z = real.bias_z.abs()
    gate(2, (z <= 4).all(), f"real 20% max |bias/MCSE|={z.max():.4f}, "
         f"violations={(~(z <= 4)).sum()}/{len(z)}")
    floor = .95-3*np.sqrt(.95*.05/coupled.n_mc)
    passed = coupled.e_coverage >= floor
    gate(3, passed.all(), f"min e-coverage={coupled.e_coverage.min():.4f}, "
         f"min excess over MC floor={(coupled.e_coverage-floor).min():.4f}, "
         f"violations={(~passed).sum()}/{len(passed)}")
    tb = real[(real.dataset == ALL) & (real.estimand == D)]
    gain = tb[tb.method == HT].groupby("graph").mse_eff_vs_node.min()
    gate(4, len(gain) == 2 and (gain >= 2).all(),
         "pooled T/B 20% node/ROI MSE " + " ".join(f"{g}={r:.3f}x" for g, r in gain.items()))
    weak = coupled[(coupled.model == "vm_CD3") & (coupled.method == GPPI)]
    loss = 1/weak.mse_eff_vs_roi
    gate(5, (loss <= 1.10).all(), f"vm_CD3 max GPPI/HT MSE={loss.max():.4f}, "
         f"violations={(~(loss <= 1.10)).sum()}/{len(loss)}")
    informative = coupled[(coupled.model == "actual_T") & (coupled.method == GPPI)]
    best = informative.groupby(["f", "graph", "estimand"]).var_eff_vs_roi.max()
    lung95 = coupled[(coupled.model == "sim_95") & (coupled.method == GPPI)].var_eff_vs_roi
    gate(6, (best >= 1.25).all() and (lung95 >= 1.25).all(),
         f"min actual_T best of pooled/Orion={best.min():.3f}x, "
         f"min Lung 95% iid/spatial={lung95.min():.3f}x")
    test = tb[(tb.direction == "debias") & (tb.theta_true > tb.theta_proxy)]
    lung = real[real.dataset == LUNG]
    _require(len(test) == 12 and len(lung) == 1, "missing real power contrasts")
    gate(7, (test.e_power >= .8).all() and (lung.e_power >= .7).all(),
         f"20% exact min T/B={test.e_power.min():.4f}, "
         f"HT={test[test.method == HT].e_power.min():.4f}, "
         f"GPPI={test[test.method == GPPI].e_power.min():.4f}, Lung HT={lung.e_power.item():.4f}")
    if not ok[4]:
        print(weak.assign(gppi_over_ht=loss).loc[loss > 1.10,
              ["graph", "estimand", "rule", "f", "gppi_over_ht", "mc_se_mse_ratio_to_roi"]]
              .to_string(index=False))
    return ok


def diagnostics(df, exact, verify):
    cols = ["dataset", "graph", "estimand", "model", "rule"]
    at20 = df[(df.f == .2) & df.method.isin([HT, GPPI])]
    display = at20[(at20.method == GPPI) | (at20.model == "none")]
    print("\n20% paired diagnostics (GPPI except pure Lung)")
    print(display[cols+["bias", "mc_se_bias", "var_eff_vs_roi", "mean_beta",
                        "wald_coverage", "e_coverage", "e_width", "e_power"]]
          .to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    if verify:
        sample = at20[(at20.estimand == D) & (at20.dataset != ORION) &
                      ((at20.model == "none") | (at20.model == "vm_CD3") |
                       (at20.model == "projected_T") | (at20.model == "sim_95"))]
        print("\n20% paired grid comparison (primary single .90 vs uniform 7, same controls)")
        print(sample[["graph", "model", "rule", "method", "e_coverage", "seven_coverage",
                      "e_width", "seven_width", "e_power", "seven_power"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    pure = exact[(exact.f == .2) & (exact.estimand == D) &
                 exact.method.isin([NODE, TILE, HT])]
    print("\nAnalytic standard errors, 20%")
    print(pure.pivot_table(index=["dataset", "graph"], columns="method", values="se",
                           aggfunc="first").to_string(float_format=lambda x: f"{x:.8f}"))


def save(df, name):
    _require(name in ("design_checks", "exact_efficiency", "recovery_coverage",
                      "directional_recovery", "patient_recovery"), "invalid output")
    suffix = ".csv.gz" if name == "patient_recovery" else ".csv"
    path = RESULTS/f"m7_{name}{suffix}"
    _require(not path.is_symlink(), f"refusing symlink {path}")
    df.to_csv(path, index=False, na_rep="NA",
              compression={"method": "gzip", "mtime": 0} if suffix.endswith(".gz") else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--n-draws", type=int, default=10000)
    parser.add_argument("--sim-draws", type=int, default=1000)
    args = parser.parse_args()
    _require(args.workers > 0 and min(args.n_draws, args.sim_draws) >= 1, "invalid run size")
    start = time.perf_counter()
    checks = enumerate_designs()
    endpoints = load_endpoints(checks)
    checks = pd.DataFrame(checks)
    exact = pd.DataFrame([row for ep in endpoints for f in BUDGETS for row in exact_efficiency(ep, f)])
    if not args.verify_only:
        save(checks, "design_checks")
        save(exact, "exact_efficiency")
    setup = time.perf_counter()-start
    print(f"Checks and analytics {setup:.2f}s. Workers={args.workers}", flush=True)
    verify = args.verify_only
    jobs = [(ep, f) for ep in endpoints for f in BUDGETS]
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for simulation, count in ((False, args.n_draws), (True, REPS*args.sim_draws)):
            now = time.perf_counter()
            draws = 500 if verify else count
            futures = [pool.submit(cohort_mc, ep, f, draws, simulation, verify)
                       for ep, f in jobs if not simulation or ep.pop.name == LUNG]
            for job in futures:
                rows.extend(job.result())
            print(f"{'Paired Lung predictors' if simulation else 'Real and pure design'} "
                  f"{draws} draws/setting {time.perf_counter()-now:.2f}s", flush=True)
        df = pd.DataFrame(rows)
        _require(not df.duplicated(["dataset", "graph", "estimand", "model", "rule",
                                    "f", "method"]).any(), "duplicate MC setting")
        if not verify:
            unit_jobs = [pool.submit(secondary, ep, f) for ep, f in jobs
                         if ep.estimand == D and ep.pop.name != ORION]
            units = pd.DataFrame([row for job in unit_jobs for row in job.result()])
            _require((units.n_mc == 2000).all(), "secondary draw count mismatch")
            eligible = units.drop_duplicates(["dataset", "unit_id"])
            print("Secondary eligibility by study")
            print(eligible.groupby("study").n_fields.agg(["count", "sum", "min", "max"]))
            neg = units[(units.f == .2) & units.negative_truth]
            print("20% per-unit upper endpoint < 0, among units with negative true D")
            print(neg.groupby(["dataset", "graph", "method", "model", "rule"])
                  .e_segregation_power.agg(["count", "mean", "median"]))
            save(units, "patient_recovery")
            directional = df[(df.direction != "none") & df.method.isin([HT, GPPI])]
            save(directional[["dataset", "graph", "estimand", "model", "rule", "f", "method",
                              "n_units", "n_fields", "n_mc", "theta_true", "theta_proxy",
                              "direction", "threshold", "wald_power", "e_power",
                              "wald_coverage", "e_coverage"]], "directional_recovery")
            save(df.drop(columns=[k for k in df if k.startswith("seven_") or
                                  k.endswith(("_power", "_segregation"))]), "recovery_coverage")
    diagnostics(df, exact, verify)
    passed = all(gate_report(checks, df, verify))
    print(f"Elapsed {time.perf_counter()-LAUNCH:.2f}s including imports")
    if verify:
        print("Verification ran in memory. No CSV files written.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

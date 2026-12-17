"""Round 39 M5. Patient-locked graph audit and inverse mSIGHT contact bounds.

The five non-oracle predictors use no held-out labels. Their inverse error
budgets are measured retrospectively. Only the mSIGHT comparator uses oracle k.
Run with --verify-only to check the graphs, predictions and small MILPs.
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.spatial.distance import pdist, squareform

from certify_then_recover import identification as ident
from certify_then_recover import stats_utils as stats
from certify_then_recover.identification import FieldGraph
from certify_then_recover.stats_utils import RESULTS, STUDIES

ANNULUS = "annulus_8_20"
CLINICAL = "clinical_0_20"
KNN = "sym_6nn"
CONTACT_GRAPHS = (CLINICAL, ANNULUS)
NONORACLE = (
    ("vm_CD3", "youden_z"), ("vm_CD3", "half_count"),
    ("actual_T", "youden_raw"), ("actual_T", "youden_z"), ("actual_T", "half_count"),
)
CONTACT = (
    ("vm_CD3", "top_k", True), ("vm_CD3", "top_k", False),
    ("vm_CD3", "youden_z", False), ("actual_T", "youden_raw", False),
    ("actual_T", "youden_z", False),
)
STATUSES = (
    "certified_mixed", "certified_segregated", "pinned_zero",
    "strict_opposite_ni", "zero_touch_one_sided", "undecided",
)
TOL = 1e-8
Predictions = dict[tuple[str, str], np.ndarray]
Row = dict[str, object]


def _require(cond: bool, msg: str) -> None:
    """Enforce scientific invariants even under `python -O`."""
    if not cond:
        raise RuntimeError(msg)


def _rewire(g: FieldGraph, distance: np.ndarray, mask: np.ndarray) -> FieldGraph:
    """Replace only the edge data and reset all lazy graph caches."""
    u, v = (a.astype(np.int32) for a in np.nonzero(np.triu(mask, 1)))
    inc: list[list[tuple[int, int]]] = [[] for _ in range(g.n)]
    for e, (i, j) in enumerate(zip(u.tolist(), v.tolist())):
        inc[i].append((j, e))
        inc[j].append((i, e))
    adj = [np.array([j for j, _ in row], dtype=np.int32) for row in inc]
    return replace(g, m=len(u), edges_u=u, edges_v=v, edge_dist=distance[u, v],
                   degree=np.array(list(map(len, adj)), dtype=np.int32), adj=adj, inc=inc,
                   _triangles=None, _sigma_cache=None, _hmix_cache=None)


def load_graphs() -> dict[str, list[FieldGraph]]:
    """Keep the Round 38 cell order and check the strict lower distance cutoff."""
    base = ident.load_fields(studies=STUDIES, verify_against_r38=True)
    _require((len(base), sum(g.n for g in base), sum(g.m for g in base),
              len({(g.study, g.patient) for g in base})) == (686, 43860, 243998, 112),
             "Loaded Round 38 cohort totals mismatch")
    graphs = {ANNULUS: base, CLINICAL: [], KNN: []}
    for g in base:
        d = squareform(pdist(g.xy))
        u, v = np.nonzero(np.triu((d >= 8) & (d <= 20), 1))
        _require(np.array_equal(u, g.edges_u) and np.array_equal(v, g.edges_v),
                 f"Annulus edge mismatch on {g.study}/{g.field}")
        graphs[CLINICAL].append(_rewire(g, d, (d > 0) & (d <= 20)))
        np.fill_diagonal(d, np.inf)
        idx = np.arange(g.n)
        order = np.lexsort((np.broadcast_to(idx, d.shape), np.broadcast_to(g.ties, d.shape), d))
        directed = np.zeros(d.shape, dtype=bool)
        directed[idx[:, None], order[:, :min(6, g.n - 1)]] = True
        graphs[KNN].append(_rewire(g, d, directed | directed.T))
    for name, fields in graphs.items():
        count = sum(g.m > 0 for g in fields)
        print(f"{name} nonempty={count}/{len(fields)} edges={sum(g.m for g in fields)}", flush=True)
        assert count == 686
    return graphs


def _youden_threshold(s: np.ndarray, y: np.ndarray) -> float:
    """Maximize training J exactly for s > t, taking the lowest optimal observed t."""
    order = np.argsort(s, kind="stable")
    x = s[order]
    ends = np.flatnonzero(np.r_[x[:-1] != x[1:], True])
    fn = np.cumsum(y[order], dtype=np.int64)[ends]
    assert 0 < fn[-1] < len(y)
    # J times (positives * negatives). The all-negative cut already includes J=0.
    numerator = (ends + 1) * fn[-1] - len(y) * fn
    return float(x[ends[np.argmax(numerator)]])


def predict(fields: Sequence[FieldGraph]) -> tuple[np.ndarray, list[Predictions]]:
    """Assign whole patients to folds once per study, then fit on four folds."""
    folds = np.full(len(fields), -1, dtype=int)
    predictions: list[Predictions] = [{} for _ in fields]
    for study in STUDIES:
        ids = [i for i, g in enumerate(fields) if g.study == study]
        patients = np.array(sorted({fields[i].patient for i in ids}))
        np.random.default_rng(stats.seed(f"m5_split:{study}")).shuffle(patients)
        assignment = {p: f for f, group in enumerate(np.array_split(patients, 5)) for p in group}
        for i in ids:
            folds[i] = assignment[fields[i].patient]
        for model in ("vm_CD3", "actual_T"):
            raw, standardized = {}, {}
            for i in ids:
                g = fields[i]
                s = g.scores[model]
                if model == "actual_T":
                    s = np.log1p(np.maximum(s, 0.0))
                assert np.isfinite(s).all()
                raw[i] = s
                sd = s.std()
                standardized[i] = (s - s.mean()) / sd if sd > 1e-12 else np.zeros_like(s)
                predictions[i][model, "half_count"] = ident.ranked_labels(s, g.n // 2, g.ties)
            for f in range(5):
                train = [i for i in ids if folds[i] != f]
                test = [i for i in ids if folds[i] == f]
                assert train and test and {fields[i].patient for i in train}.isdisjoint(
                    fields[i].patient for i in test)
                y = np.concatenate([fields[i].y_true for i in train])
                for rule, scale in (("youden_z", standardized), ("youden_raw", raw)):
                    if (model, rule) not in NONORACLE:
                        continue
                    t = _youden_threshold(np.concatenate([scale[i] for i in train]), y)
                    for i in test:
                        predictions[i][model, rule] = (scale[i] > t).astype(np.int8)
    # Isolate the sole use of test k from every training and non-oracle prediction step.
    for g, pred in zip(fields, predictions):
        pred["vm_CD3", "top_k"] = ident.ranked_labels(g.scores["vm_CD3"], int(g.y_true.sum()), g.ties)
    assert (folds >= 0).all()
    return folds, predictions


def verified_predictions(graphs: dict[str, list[FieldGraph]]) -> tuple[np.ndarray, list[Predictions]]:
    """Recompute independently on each graph and compare every field and cell."""
    base = graphs[ANNULUS]
    folds, preds = predict(base)
    for name in (CLINICAL, KNN):
        other_folds, other = predict(graphs[name])
        _require(np.array_equal(folds, other_folds), f"Fold mismatch on {name}")
        for g, h, a, b in zip(base, graphs[name], preds, other, strict=True):
            _require((g.study, g.patient, g.core, g.field) == (h.study, h.patient, h.core, h.field),
                     f"Field metadata mismatch on {name}/{g.field}")
            _require(all(getattr(g, key) is getattr(h, key) for key in ("cid", "xy", "y_true", "ties", "scores")),
                     f"Node payload identity mismatch on {name}/{g.field}")
            _require(a.keys() == b.keys() and all(np.array_equal(a[key], b[key]) for key in a),
                     f"Prediction mismatch on {name}/{g.field}")
    print("Split and prediction mismatches=0 (112 patients, 686 fields, 6 predictors, 3 graphs)", flush=True)
    return folds, preds


def mixing(g: FieldGraph, y: np.ndarray) -> dict[str, float]:
    """Binary edge mixing, Newman nominal assortativity and Geary C."""
    y = np.asarray(y, dtype=np.int64)
    _require(y.shape == (g.n,) and bool(np.isin(y, (0, 1)).all()), f"Non-binary label vector on {g.field}")
    k = int(y.sum())
    a, b = y[g.edges_u], y[g.edges_v]
    h = float(np.mean(a != b))
    hm = ident.h_mix(g.n, k)
    d = h - hm
    a1 = float(g.degree[y == 1].sum()) / (2 * g.m)
    expected = a1**2 + (1 - a1)**2
    r = (1 - h - expected) / (1 - expected) if 1 - expected > 1e-12 else np.nan
    geary, err = np.nan, np.nan
    if 0 < k < g.n:
        ss = float(np.sum((y.astype(np.float64) - (k / g.n))**2))
        geary = (g.n - 1) / (4 * g.m) * (2 * int(np.sum((a - b)**2))) / ss
        err = abs(d - hm * (geary - 1))
        _require(err < 1e-12, f"Geary C identity error {err} on {g.field}")
    return dict(D=d, H=h, H_mix=hm, r=r, C_geary=geary, geary_err=err)


def verify_geary(graphs: dict[str, list[FieldGraph]], preds: list[Predictions]) -> None:
    """Check every truth and all nondegenerate Part A predictions."""
    for name, fields in graphs.items():
        errors = [mixing(g, y)["geary_err"] for g, p in zip(fields, preds)
                  for y in (g.y_true, *(p[key] for key in NONORACLE))]
        print(f"{name} Geary n={np.isfinite(errors).sum()} max_err={np.nanmax(errors):.16g}", flush=True)


def classify(ld: float, lp: float, up: float, ud: float, tol: float = TOL) -> str:
    """Separate two-sided witnesses, one-sided zero and a point mass at zero."""
    first = (ld > tol, ud < -tol, abs(ld) <= tol and abs(ud) <= tol, lp < -tol and up > tol)
    touch = not any(first) and ((ld >= -tol and lp <= tol and up > tol) or
                                (ud <= tol and up >= -tol and lp < -tol))
    flags = (*first, touch, not any(first) and not touch)
    assert sum(flags) == 1, (ld, lp, up, ud)
    return STATUSES[flags.index(True)]


def errors(z: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    """Inverse FP and FN counts with z fixed."""
    return int(np.count_nonzero(z > y)), int(np.count_nonzero(z < y))


@lru_cache(maxsize=128)
def _null_table(hist: tuple[int, ...]) -> np.ndarray:
    """Exact hypergeometric probabilities by degree, including isolated cells."""
    n = sum(hist)
    terms = [(d, count, math.comb(n - 1, d)) for d, count in enumerate(hist) if count]
    mu = np.zeros(n + 1)
    for k in range(1, n):
        no_b = math.fsum(count * math.comb(k - 1, d) / den
                         for d, count, den in terms if d <= k - 1)
        mu[k] = (n - no_b) / n
    mu.flags.writeable = False
    return mu


def _nulls(g: FieldGraph) -> np.ndarray:
    return _null_table(tuple(np.bincount(g.degree).tolist()))


def mu_ftb(graph: FieldGraph, k: int) -> float:
    """Mean fraction of T cells touching B under uniform permutation at fixed k."""
    return float(_nulls(graph)[k])


def ftb(graph: FieldGraph, y: np.ndarray) -> float:
    """Count each T cell with at least one B neighbor exactly once."""
    k = int(y.sum())
    if k == 0 or k == graph.n:
        return 0.0
    u, v = graph.edges_u, graph.edges_v
    touches_b = np.zeros(graph.n, dtype=bool)
    touches_b[u[y[v] == 0]] = True
    touches_b[v[y[u] == 0]] = True
    return int(touches_b[y == 1].sum()) / k


def delta_ftb(graph: FieldGraph, y: np.ndarray) -> float:
    return ftb(graph, y) - mu_ftb(graph, int(y.sum()))


def _closed(g: FieldGraph) -> np.ndarray:
    """Closed neighborhoods. A noncontact T has an all-T closed neighborhood."""
    a = np.eye(g.n, dtype=np.int32)
    a[g.edges_u, g.edges_v] = a[g.edges_v, g.edges_u] = 1
    return a


def _cluster_starts(g: FieldGraph, z: np.ndarray, fp: int, fn: int, exact: bool,
                    closed: np.ndarray, mu: np.ndarray) -> Iterator[np.ndarray]:
    """Try clusters of T or B around every cell, respecting both error budgets.

    Within each predicted class, take a distance-ordered prefix. The two last
    ranks in a closed neighborhood tell when that neighborhood becomes all T.
    A cumulative histogram scores every feasible pair of prefix sizes at once.
    """
    pos, neg = np.flatnonzero(z), np.flatnonzero(1 - z)
    p0 = len(pos) - fp
    t = np.arange(p0, len(pos) + 1)[:, None] + np.arange(fn + 1)
    src, dst = np.nonzero(closed)
    offsets = np.searchsorted(src, np.arange(g.n))
    distance = squareform(pdist(g.xy))
    for direction in (1, -1):
        d = direction * distance
        p = pos[np.argsort(d[:, pos], kind="stable")]
        q = neg[np.argsort(d[:, neg], kind="stable")]
        ranks = np.zeros((g.n, g.n), dtype=np.int32)
        rows = np.arange(g.n)[:, None]
        ranks[rows, p] = np.arange(1, len(pos) + 1)
        ranks[rows, q] = -np.arange(1, len(neg) + 1)
        neighbors = ranks[:, dst]
        a = np.maximum(0, np.maximum.reduceat(neighbors, offsets, axis=1) - p0)
        b = np.clip(-np.minimum.reduceat(neighbors, offsets, axis=1), 0, fn + 1)
        if exact:
            center = np.argmax(((a == 0) & (b <= fn)).sum(axis=1))
            i, j = 0, fn
        else:
            shape = (g.n, fp + 1, fn + 2)
            index = (rows * (fp + 1) + a) * (fn + 2) + b
            hist = np.bincount(index.ravel(), minlength=math.prod(shape)).reshape(shape)
            interior = hist[:, :, :-1].cumsum(1).cumsum(2)
            delta = (t - interior) / np.maximum(1, t) - mu[t]
            center, i, j = np.unravel_index(delta.argmin(), delta.shape)
        y = np.zeros_like(z)
        y[p[center, :p0 + i]] = y[q[center, :j]] = 1
        yield y


def _search(g: FieldGraph, z: np.ndarray, fp: int, fn: int, exact: bool,
            closed: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Feasible greedy descent/ascent with spatial and random restarts.

    For single flips, count destroyed and newly completed all-T neighborhoods.
    For pairs, correct overlapping neighborhoods with 0, 1 or 2 missing T cells
    for double removal, swap or double addition respectively.
    """
    if not (fp or fn):
        return z.copy(), z.copy()
    rng = np.random.default_rng(stats.seed(f"m5_primal:{g.study}:{g.field}"))
    pos, neg = np.flatnonzero(z), np.flatnonzero(1 - z)
    starts = [] if exact else [z]
    for _ in range(2):
        y = z.copy()
        y[rng.choice(pos, fp, replace=False)] = 0
        y[rng.choice(neg, fn, replace=False)] = 1
        starts.append(y)
    if not exact:
        starts.append(np.maximum(z, starts[-1]))
    starts.extend(_cluster_starts(g, z, fp, fn, exact, closed, mu))
    pii, pjj = np.triu_indices(g.n, 1)

    def improve(start: np.ndarray, sign: int) -> np.ndarray:
        y = start.copy()
        for _ in range(min(g.n, 32)):
            k = int(y.sum())
            missing = closed @ (1 - y)
            interior = int(np.count_nonzero(missing == 0))
            value = (k - interior) / max(1, k) - mu[k]
            step = 1 - 2 * y.astype(int)
            dfp, dfn = -z * step, (1 - z) * step
            used_fp, used_fn = errors(z, y)
            left_fp, left_fn = fp - used_fp, fn - used_fn
            gain = np.where(y == 0, closed @ (missing == 1), -(closed @ (missing == 0)))
            if not exact:
                t = k + step
                vals = (t - interior - gain) / np.maximum(1, t) - mu[t]
                vals = np.where((dfp <= left_fp) & (dfn <= left_fn), sign * vals, np.inf)
                best = np.argmin(vals)
                if vals[best] < sign * value - 1e-15:
                    y[best] ^= 1
                    continue
            a, b = dfp[pii] + dfp[pjj], dfn[pii] + dfn[pjj]
            valid = ((a == 0) & (b == 0)) if exact else ((a <= left_fp) & (b <= left_fn))
            if not valid.any():
                break
            i, j = pii[valid], pjj[valid]
            change = gain[i] + gain[j]
            required = 2 - y[i] - y[j]
            for r in (0, 1, 2):
                which = required == r
                if which.any():
                    rows = closed[missing == r]
                    shared = np.einsum("ij,ik->jk", rows, rows)[i[which], j[which]]
                    change[which] += (-shared if r == 1 else shared)
            t = k + step[i] + step[j]
            vals = sign * ((t - interior - change) / np.maximum(1, t) - mu[t])
            best = np.argmin(vals)
            if vals[best] >= sign * value - 1e-15:
                break
            y[[i[best], j[best]]] ^= 1
        return y

    candidates = list({s.tobytes(): s for s in starts}.values())
    ordered = sorted(candidates, key=lambda y: delta_ftb(g, y))
    for sign in (1, -1):
        if sign < 0:
            # No contact fraction exceeds one, and mu is decreasing on 1..n-1.
            high = min(g.n - 1, len(pos) + fn - (fp if exact else 0))
            if high > 0 and delta_ftb(g, ordered[-1]) >= 1 - mu[high]:
                continue
        candidates.extend(improve(s, sign) for s in ordered[::sign][:2])
    values = [delta_ftb(g, s) for s in candidates]
    return candidates[np.argmin(values)], candidates[np.argmax(values)]


@dataclass
class MSightBounds:
    """Outer bounds and attained extrema. HiGHS status 1 denotes a limit."""
    L_dual: float
    L_primal: float
    U_primal: float
    U_dual: float
    status: str
    witness_min: np.ndarray
    witness_max: np.ndarray
    milp_status_min: int
    milp_status_max: int
    runtime_sec: float


def _contact_floor(closed: np.ndarray, z: np.ndarray, p0: int, fn: int, high: int,
                   possible: np.ndarray, min_size: np.ndarray) -> np.ndarray:
    """Valid lower cuts on the number of contacts at each k.

    Every set of noncontact T cells requires the union of their closed
    neighborhoods to be T. For small support sets, merge identical unions,
    retaining the greatest possible number of noncontacts. If the table grows
    too large, discard it entirely and use the individual necessary conditions.
    """
    n = len(z)
    ts = np.arange(n + 1)
    floor = np.maximum(0, ts - np.searchsorted(np.sort(min_size[possible]), ts, side="right"))
    # Keep the exhaustive validation independent of this extra large-field cut.
    if n <= 14 or np.count_nonzero(possible) > 64:
        return floor
    neg = int.from_bytes(np.packbits(1 - z), "little")
    unions = {0: 0}
    for packed in np.packbits(closed[possible], axis=1):
        mask = int.from_bytes(packed, "little")
        updated = unions.copy()
        for prior, count in unions.items():
            required = prior | mask
            if (required & neg).bit_count() <= fn and required.bit_count() <= high:
                updated[required] = max(updated.get(required, 0), count + 1)
        if len(updated) > 20000:
            return floor
        unions = updated
    maximum = np.zeros(n + 1, dtype=int)
    for required, count in unions.items():
        first = max(required.bit_count(), p0 + (required & neg).bit_count())
        if first <= high:
            maximum[first] = max(maximum[first], count)
    return np.maximum(floor, ts - np.maximum.accumulate(maximum))


def _contact_milp(g: FieldGraph, z: np.ndarray, fp: int, fn: int, exact: bool,
                  closed: np.ndarray, mu: np.ndarray
                  ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, LinearConstraint, np.ndarray]:
    """Build y, c and, only for variable k, one-hot u and disaggregated C."""
    n, kh = g.n, int(z.sum())
    low, high = (kh - fp + fn,) * 2 if exact else (kh - fp, kh + fn)
    ts = list(range(low, high + 1)) if low < high else []
    nv = 2 * (n + len(ts))
    integral = np.zeros(nv, dtype=np.uint8)
    integral[:n] = 1
    upper = np.ones(nv)
    upper[n:2*n] = g.degree > 0
    obj = np.zeros(nv)
    ri, ci, data, lb, ub = [], [], [], [], []

    def add(row: dict[int, float], lo: float = -np.inf, hi: float = np.inf) -> None:
        ri.extend([len(lb)] * len(row))
        ci.extend(row)
        data.extend(row.values())
        lb.append(lo)
        ub.append(hi)

    add({i: 1 for i in np.flatnonzero(z)}, kh - fp, kh - fp if exact else np.inf)
    add({i: 1 for i in np.flatnonzero(1 - z)}, fn if exact else 0, fn)
    # A noncontact T needs its entire closed neighborhood. Any impossible
    # neighborhood forces c_i=y_i, even before branching.
    need = closed @ (1 - z)
    min_size = np.maximum(kh - fp + need, g.degree + 1)
    possible = (need <= fn) & (min_size <= high)
    floor = _contact_floor(closed, z, kh - fp, fn, high, possible, min_size)
    for i, neighbors in enumerate(g.adj):
        if not len(neighbors):
            continue
        c = n + i
        add({c: 1, i: -1}, -np.inf if possible[i] else 0, 0)
        add({c: 1, **{int(j): 1 for j in neighbors}}, hi=len(neighbors))
        for j in neighbors:
            add({i: 1, int(j): -1, c: -1}, hi=0)
    offset = 0.0
    if not ts:
        if 0 < low < n:
            obj[n:2*n] = 1 / low
            offset = -mu[low]
            add(dict.fromkeys(range(n, 2*n), 1), lo=floor[low])
    else:
        us = range(2*n, 2*n + len(ts))
        cs = range(2*n + len(ts), nv)
        integral[us] = 1
        # At most n-t B cells can cover T cells. Overlaps only reduce coverage.
        coverage = np.r_[0, np.cumsum(np.sort(g.degree)[::-1])]
        upper[cs] = np.minimum(ts, coverage[n - np.asarray(ts)])
        add(dict.fromkeys(us, 1), 1, 1)
        add({**dict.fromkeys(range(n), 1), **{u: -t for u, t in zip(us, ts)}}, 0, 0)
        add({**dict.fromkeys(cs, 1), **dict.fromkeys(range(n, 2*n), -1)}, 0, 0)
        for t, u, c in zip(ts, us, cs):
            # Inactive C_t vanish. The unique active C_t must equal sum_i c_i.
            add({c: 1, u: -t}, hi=0)
            if floor[t] > 0:
                add({c: 1, u: -floor[t]}, lo=0)
            if 0 < t < n:
                obj[c], obj[u] = 1 / t, -mu[t]
    matrix = csc_matrix((data, (ri, ci)), shape=(len(lb), nv), dtype=float)
    return obj, offset, integral, upper, LinearConstraint(matrix, lb, ub), floor


def _incumbent_cut(low: int, high: int, mu: np.ndarray, value: float, sign: int,
                   upper: np.ndarray, floor: np.ndarray) -> LinearConstraint:
    """Restrict each cardinality to integer contact counts no worse than a witness."""
    n = len(mu) - 1
    t = np.arange(low, high + 1)
    # sign * C_t <= floor(sign * (value + mu_t) * t) for active t.
    cap = np.floor(sign * (value + mu[t]) * t + 1e-8)
    cap[(t == 0) | (t == n)] = 0 if sign * value >= -1e-12 else -1
    if low == high:
        return LinearConstraint(np.r_[np.zeros(n), np.full(n, sign)], -np.inf, cap[0])
    size = len(t)
    r = np.arange(size)
    # Fix impossible choices before presolve, including the all-T endpoint.
    feasible = (floor[t] <= cap) if sign == 1 else (upper[-size:] >= -cap)
    assert feasible.any()
    upper[2*n + r[~feasible]] = 0
    mat = csc_matrix((np.r_[-cap, np.full(size, sign)], (np.tile(r, 2), 2*n + np.arange(2*size))),
                     shape=(size, 2*n + 2*size))
    return LinearConstraint(mat, -np.inf, 0)


def solve_msight_bounds(graph: FieldGraph, z: np.ndarray, b_fp: int, b_fn: int,
                        exact_counts: bool = False, time_limit: float = 2.0,
                        mip_rel_gap: float = 1e-6) -> MSightBounds:
    """Optimize both centered contact extremes, retaining feasible time-limit witnesses."""
    started = time.perf_counter()
    z = np.asarray(z)
    if z.shape != (graph.n,) or not np.isin(z, [0, 1]).all():
        raise ValueError("z must be a binary label vector of length n")
    z = z.astype(np.int8)
    if any(int(b) != b or b < 0 for b in (b_fp, b_fn)):
        raise ValueError("Expected nonnegative integer FP and FN budgets")
    kh = int(z.sum())
    fp, fn = min(int(b_fp), kh), min(int(b_fn), graph.n - kh)
    if exact_counts and (fp, fn) != (b_fp, b_fn):
        raise ValueError("Infeasible exact counts")
    closed, mu = _closed(graph), _nulls(graph)
    witnesses = list(_search(graph, z, fp, fn, exact_counts, closed, mu))
    obj, offset, integral, upper, constraints, floor = _contact_milp(
        graph, z, fp, fn, exact_counts, closed, mu)
    low, high = (kh - fp + fn,) * 2 if exact_counts else (kh - fp, kh + fn)
    duals, codes = [], []
    for sign, start in zip((1, -1), witnesses[:2]):
        ub = upper.copy()
        cutoff = _incumbent_cut(low, high, mu, delta_ftb(graph, start), sign, ub, floor)
        res = milp(sign * obj, integrality=integral, bounds=Bounds(0, ub),
                   constraints=(constraints, cutoff),
                   options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)})
        if res.status not in (0, 1):
            raise RuntimeError(f"{graph.field} mSIGHT MILP failed: {res.message}")
        codes.append(int(res.status))
        raw = getattr(res, "mip_dual_bound", None)
        duals.append(sign * float(raw) + offset if raw is not None and np.isfinite(raw) else -sign)
        if res.x is not None:
            y = np.rint(res.x[:graph.n]).astype(np.int8)
            assert np.max(np.abs(res.x[:graph.n] - y)) <= 1e-5
            assert abs(delta_ftb(graph, y) - (sign * res.fun + offset)) <= 1e-5
            witnesses.append(y)
    for y in witnesses:
        a, b = errors(z, y)
        assert np.isin(y, [0, 1]).all() and a <= fp and b <= fn
        assert not exact_counts or (a, b) == (fp, fn)
    vals = [delta_ftb(graph, y) for y in witnesses]
    lp, up = min(vals), max(vals)
    lo, hi = witnesses[np.argmin(vals)], witnesses[np.argmax(vals)]
    assert duals[0] - 1e-6 <= lp <= up <= duals[1] + 1e-6, (graph.field, duals, vals)
    ld, ud = min(duals[0], lp), max(duals[1], up)
    assert lp == delta_ftb(graph, lo) and up == delta_ftb(graph, hi)
    return MSightBounds(ld, lp, up, ud, classify(ld, lp, up, ud), lo, hi, *codes,
                        time.perf_counter() - started)


Task = tuple[str, FieldGraph, int, Predictions, float]


def _tasks(graphs: dict[str, list[FieldGraph]], names: Sequence[str], folds: np.ndarray,
           preds: list[Predictions], limit: float, small: bool = False) -> Iterator[Task]:
    for name in names:
        for g, fold, p in zip(graphs[name], folds, preds, strict=True):
            if not small or g.n <= 14:
                yield name, g, int(fold), p, limit


def _metadata(name: str, g: FieldGraph, fold: int) -> Row:
    return dict(graph=name, study=g.study, patient=g.patient, core=g.core,
                field=g.field, test_fold=fold, n=g.n, m=g.m)


def _brute_field(task: Task) -> list[Row]:
    """Enumerate all states independently of the optimizer and the analytic null."""
    name, g, fold, preds, limit = task
    states = ((np.arange(1 << g.n)[:, None] >> np.arange(g.n)) & 1).astype(np.int8)
    k = states.sum(axis=1)
    adjacency = np.zeros((g.n, g.n), dtype=np.int8)
    adjacency[g.edges_u, g.edges_v] = adjacency[g.edges_v, g.edges_u] = 1
    hits = ((states == 1) & (((1 - states) @ adjacency) > 0)).sum(axis=1)
    f = hits / np.maximum(k, 1)
    # Sum integer numerators within strata before dividing to avoid cancellation.
    mu_enum = np.bincount(k, weights=hits) / (np.bincount(k) * np.maximum(np.arange(g.n + 1), 1))
    mu_err = float(np.max(np.abs(mu_enum - _nulls(g))))
    _require(mu_err < 1e-12, f"mSIGHT null error {mu_err} on {name}/{g.field}")
    delta = f - mu_enum[k]
    rows = []
    for model, rule, exact in CONTACT:
        z = preds[model, rule]
        fp, fn = errors(z, g.y_true)
        a = np.count_nonzero(states < z, axis=1)
        b = np.count_nonzero(states > z, axis=1)
        ok = ((a == fp) & (b == fn)) if exact else ((a <= fp) & (b <= fn))
        lower, upper = float(delta[ok].min()), float(delta[ok].max())
        result = solve_msight_bounds(g, z, fp, fn, exact, time_limit=limit)
        ld, lp = result.L_dual, result.L_primal
        up, ud = result.U_primal, result.U_dual
        err = max(abs(ld - lower), abs(lp - lower), abs(up - upper), abs(ud - upper))
        _require(err < 1e-12, f"mSIGHT MILP brute-force mismatch {err} on {name}/{g.field}/{model}/{rule}/{exact}")
        rows.append(dict(**_metadata(name, g, fold), model=model, rule=rule, exact_counts=exact,
                         fp=fp, fn=fn, n_states=len(states), n_feasible=int(ok.sum()),
                         mu_max_err=mu_err, L_enum=lower, U_enum=upper,
                         L_dual=ld, L_primal=lp, U_primal=up, U_dual=ud,
                         milp_status_min=result.milp_status_min, milp_status_max=result.milp_status_max,
                         status=result.status, bounds_max_err=err, max_err=max(mu_err, err)))
    return rows


def verify_bruteforce(pool: ProcessPoolExecutor, tasks: Iterator[Task]) -> None:
    """Check both ends of both enclosures on all 98 small fields per graph across all 5 settings."""
    checks = pd.DataFrame(row for group in pool.map(_brute_field, tasks) for row in group)
    for name in CONTACT_GRAPHS:
        part = checks[checks.graph == name]
        _require(len(part) == 98 * len(CONTACT) and len(part.drop_duplicates(["study", "field"])) == 98,
                 f"Unexpected brute-force row count on {name}: {len(part)}")
        print(f"{name} brute force fields=98 checks={len(part)} "
              f"mu_max_err={part.mu_max_err.max():.16g} bounds_max_err={part.bounds_max_err.max():.16g}",
              flush=True)
    _require(float(checks.max_err.max()) < 1e-12, f"Brute-force max_err={checks.max_err.max()}")
    checks.to_csv(RESULTS / "m5_msight_bruteforce.csv", index=False)


def _bounds(g: FieldGraph, z: np.ndarray, fp: int, fn: int, exact: bool,
            contact: bool, truth: float, limit: float) -> Row:
    """Retry only undecided fields. Keep the best valid bounds from either pass."""
    ld, lp, up, ud = -np.inf, np.inf, -np.inf, np.inf
    seconds, timeouts = 0.0, 0
    for attempt, seconds_per_direction in enumerate((limit, max(6.0, 4 * limit)), 1):
        if contact:
            result = solve_msight_bounds(g, z, fp, fn, exact_counts=exact,
                                         time_limit=seconds_per_direction)
        else:
            result = ident.solve_bounds(g, z, mode="inverse", b_fp=fp, b_fn=fn,
                                        exact_counts=False, need_tight_bounds=True,
                                        time_limit=seconds_per_direction, mip_rel_gap=1e-5)
            _require(not result.infeasible, f"Infeasible inverse audit on {g.field}")
        _require(result.L_dual - 1e-6 <= truth <= result.U_dual + 1e-6,
                 f"Truth soundness violation on {g.field}: truth={truth}, bounds=({result.L_dual}, {result.U_dual})")
        _require(result.L_dual - 1e-6 <= result.L_primal <= result.U_primal <= result.U_dual + 1e-6,
                 f"Primal-dual ordering violation on {g.field}")
        ld, ud = max(ld, result.L_dual), min(ud, result.U_dual)
        lp, up = min(lp, result.L_primal), max(up, result.U_primal)
        seconds += result.runtime_sec
        timeouts += int(result.milp_status_min == 1) + int(result.milp_status_max == 1)
        _require(ld - 1e-6 <= lp <= up <= ud + 1e-6, f"Merged bound violation on {g.field}")
        ld, ud = min(ld, lp), max(ud, up)
        status = classify(ld, lp, up, ud)
        if attempt == 1:
            first = status
        if status != "undecided":
            break
    _require(ld - 1e-6 <= truth <= ud + 1e-6, f"Final soundness violation on {g.field}")
    return dict(L_dual=ld, L_primal=lp, U_primal=up, U_dual=ud,
                W_dual=ud - ld, W_primal=up - lp, solver_gap=(lp - ld) + (ud - up),
                status=status, ni_any=int(lp <= TOL and up >= -TOL),
                strict_opposite=int(status == "strict_opposite_ni"),
                strict_ni_5pp=int(lp <= -0.05 + TOL and up >= 0.05 - TOL),
                cert=int(status in STATUSES[:2]), pass1_status=first, passes=attempt,
                milp_status_min=result.milp_status_min, milp_status_max=result.milp_status_max,
                timeout_directions=timeouts, runtime_sec=seconds)


def _audit_field(task: Task, contact: bool) -> list[Row]:
    """One graph and field with all five settings for the selected endpoint."""
    name, g, fold, preds, limit = task
    settings = CONTACT if contact else [(model, rule, False) for model, rule in NONORACLE]
    k = int(g.y_true.sum())
    if contact:
        f = ftb(g, g.y_true)
        truth = f - mu_ftb(g, k)
    else:
        true_mix = mixing(g, g.y_true)
        truth = true_mix["D"]
    rows = []
    for model, rule, exact in settings:
        z = preds[model, rule]
        kh = int(z.sum())
        fp, fn = errors(z, g.y_true)
        row = dict(**_metadata(name, g, fold), model=model, rule=rule, exact_counts=exact,
                   k_true=k, k_hat=kh, fp=fp, fn=fn, degen_pred=int(kh in (0, g.n)),
                   cell_acc=(g.n - fp - fn) / g.n,
                   bal_acc=1 - 0.5 * (fn / k + fp / (g.n - k)) if 0 < k < g.n else np.nan)
        if contact:
            f_pred = ftb(g, z)
            pred = f_pred - mu_ftb(g, kh)
            row.update(F_true=f, F_pred=f_pred, Delta_true=truth, Delta_pred=pred,
                       delta_Delta=pred - truth)
        else:
            pred_mix = mixing(g, z)
            pred = pred_mix["D"]
            for key in ("D", "H", "H_mix", "r", "C_geary"):
                row[key + "_true"], row[key + "_pred"] = true_mix[key], pred_mix[key]
            row.update(delta_D=pred - truth, delta_r=pred_mix["r"] - true_mix["r"],
                       geary_max_err=float(np.nanmax([true_mix["geary_err"], pred_mix["geary_err"]])))
        row.update(mixed_to_seg=int(truth > TOL and pred < -TOL),
                   seg_to_mixed=int(truth < -TOL and pred > TOL))
        row.update(_bounds(g, z, fp, fn, exact, contact, truth, limit))
        rows.append(row)
    return rows


def summarize(fields: pd.DataFrame, contact: bool) -> pd.DataFrame:
    """Core then patient means. Directional rates use all fields as denominator.

    Holm families contain all study and pooled comparisons for each endpoint.
    Paired r differences use only fields with both assortativities defined.
    """
    grouping = ["graph", "model", "rule", "exact_counts"]
    rates = {"strict_ni": "strict_opposite", "ni_any": "ni_any", "strict_ni_5pp": "strict_ni_5pp",
             "cert": "cert"}
    metrics = (["F_true", "F_pred", "Delta_true", "Delta_pred", "delta_Delta"] if contact else
               ["D_true", "D_pred", "delta_D", "r_true", "r_pred", "delta_r"])
    metrics += ["W_dual", "W_primal", "solver_gap", "mixed_to_seg", "seg_to_mixed", "cell_acc", "bal_acc"]
    tests = ["delta_Delta"] if contact else ["delta_D", "delta_r"]
    rows = []
    for config, subset in fields.groupby(grouping, sort=False):
        pts = stats.patient_aggregate(subset, [*rates.values(), *metrics], group_cols=("study",), core_col="core")
        for study in (*STUDIES, "All_112pts"):
            df = subset[subset.study == study] if study in STUDIES else subset
            pt = pts[pts.study == study] if study in STUDIES else pts
            if not len(df):
                continue
            tag = ("m5", contact, *config, study)
            row = dict(zip(grouping, config))
            row.update(study=study, n_fields=len(df), n_patients=len(pt), n_cells=int(df.n.sum()),
                       cell_acc=1 - (df.fp.sum() + df.fn.sum()) / df.n.sum(),
                       field_cell_acc=df.cell_acc.mean(), degen_fields=int(df.degen_pred.sum()),
                       escalated_fields=int((df.passes > 1).sum()),
                       timeout_fields=int((df.timeout_directions > 0).sum()))
            for key in (*STATUSES, "ni_any", "strict_ni_5pp", "cert", "mixed_to_seg", "seg_to_mixed"):
                count = int((df.status == key).sum() if key in STATUSES else df[key].sum())
                row["n_" + key], row["frac_" + key] = count, count / len(df)
            truth_col = "Delta_true" if contact else "D_true"
            n_tmix = int((df[truth_col] > TOL).sum())
            n_tseg = int((df[truth_col] < -TOL).sum())
            row["n_true_mixed"] = n_tmix
            row["n_true_seg"] = n_tseg
            row["cond_mixed_to_seg"] = row["n_mixed_to_seg"] / n_tmix if n_tmix > 0 else np.nan
            row["cond_seg_to_mixed"] = row["n_seg_to_mixed"] / n_tseg if n_tseg > 0 else np.nan
            _require(sum(row["n_" + s] for s in STATUSES) == len(df), f"Status partition mismatch on {tag}")
            for label, key in rates.items():
                col = "pt_" + label
                row[col], row[col + "_lo"], row[col + "_hi"] = stats.ci(pt[key], (tag, key), nboot=20000)
            for key in metrics:
                row["pt_" + key] = pt[key].mean()
            if not contact:
                row["geary_max_err"] = df.geary_max_err.max()
                for key in ("r_true", "r_pred", "delta_r"):
                    row["n_pt_" + key] = int(pt[key].count())
            # Deduplicate paired predictor hypotheses across exact_counts (identical truth & pred)
            hyp_key = (config[0], config[1], config[2], study)
            for key in tests:
                row["p_flip_" + key] = stats.flip(pt[key], ("m5", contact, *hyp_key, key))
            rows.append(row)
    summary = pd.DataFrame(rows)
    hyp_cols = ["graph", "model", "rule", "study"]
    for key in tests:
        uniq = summary.drop_duplicates(subset=hyp_cols).copy()
        uniq["p_holm_" + key] = stats.holm(uniq["p_flip_" + key])
        summary = summary.merge(uniq[[*hyp_cols, "p_holm_" + key]], on=hyp_cols, how="left", validate="many_to_one")
    return summary


def _run_audit(pool: ProcessPoolExecutor, tasks: Iterator[Task], contact: bool) -> None:
    worker = partial(_audit_field, contact=contact)
    fields = pd.DataFrame(row for group in pool.map(worker, tasks) for row in group)
    assert len(fields) == 686 * 5 * (2 if contact else 3)
    summary = summarize(fields, contact)
    assert len(summary) == (40 if contact else 60)
    assert (summary.loc[summary.study == "All_112pts", "n_patients"] == 112).all()
    detail, overview = (("msight_ftb_bounds", "msight_summary") if contact else
                        ("multigraph_fields", "multigraph_nonoracle"))
    fields.to_csv(RESULTS / f"m5_{detail}.csv.gz", index=False)
    summary.to_csv(RESULTS / f"m5_{overview}.csv", index=False)
    print(f"{detail} rows={len(fields)} escalated={(fields.passes > 1).sum()} "
          f"undecided={(fields.status == 'undecided').sum()} "
          f"timeouts={fields.timeout_directions.sum()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, help="parallel field workers (default 3)")
    parser.add_argument("--time-limit", type=float, default=1.5, help="HiGHS seconds per direction for Part A (default 1.5)")
    parser.add_argument("--contact-time-limit", type=float, default=None, help="HiGHS seconds per direction for Part B (default: --time-limit)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="run graph, prediction, Geary and exhaustive checks only")
    mode.add_argument("--skip-bruteforce", action="store_true", help="omit the small-field checks before both audits")
    args = parser.parse_args()
    contact_tl = args.time_limit if args.contact_time_limit is None else args.contact_time_limit
    if args.workers < 1 or not math.isfinite(args.time_limit) or args.time_limit <= 0 or not math.isfinite(contact_tl) or contact_tl <= 0:
        parser.error("workers and time limits must be positive")
    graphs = load_graphs()
    folds, preds = verified_predictions(graphs)
    if args.verify_only:
        verify_geary(graphs, preds)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.skip_bruteforce:
            verify_bruteforce(pool, _tasks(graphs, CONTACT_GRAPHS, folds, preds, contact_tl, small=True))
        if args.verify_only:
            return
        _run_audit(pool, _tasks(graphs, tuple(graphs), folds, preds, args.time_limit), contact=False)
        _run_audit(pool, _tasks(graphs, CONTACT_GRAPHS, folds, preds, contact_tl), contact=True)


if __name__ == "__main__":
    main()

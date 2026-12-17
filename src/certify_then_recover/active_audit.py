"""M6. Fixed-label partial identification and patient-locked cell audits.

M6 post-restart revision. Reserve nine calibration units at alpha=.10
when feasible (7 train / 9 calibrate for 16 non-test units). Re-running a
part replaces its own m6 CSVs. Both Niche graphs use 6 s per radius MILP
independently of the audit time limit.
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
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
from multiprocessing import get_context

if __name__ in ("__main__", "__mp_main__"):
    for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, vstack
from scipy.spatial.distance import cdist
from scipy.special import ndtri

from certify_then_recover import identification as ident
from certify_then_recover.stats_utils import RESULTS, R38_RESULTS, STUDIES, ci, flip, holm, patient_weights, seed, sign_test

FRACTIONS = (0., .05, .10, .20, .30, .50)
ACCURACIES = (70, 75, 80, 85, 90, 92, 95, 97, 99)
EXACT, TOTAL, WORST = "exact_fpfns", "conformal_total", "conformal_worst_window"
MIX, SEG = "certified_mixed", "certified_segregated"
MISMATCH = "infeasible_budget_mismatch"
STATES = (MIX, SEG, "pinned_zero", "strict_opposite_ni", "zero_touch_one_sided", "undecided", MISMATCH)
STRATEGIES = ("graph_risk", "degree_only", "uncertainty_only", "random")
NICHE = "Niche"
CORE_UNIT = "core (n=20, descriptive)"
TOL = 1e-9
EPS = 1e-6


def classify(ld, lp, up, ud, tol=TOL):
    if ld > tol:
        return MIX
    if ud < -tol:
        return SEG
    if abs(ld) <= tol and abs(ud) <= tol:
        return "pinned_zero"
    if lp < -tol and up > tol:
        return "strict_opposite_ni"
    # A one-sided outer bound alone does not show that zero is attainable.
    if (ld >= -tol and lp <= tol and up > tol) or (ud <= tol and up >= -tol and lp < -tol):
        return "zero_touch_one_sided"
    return "undecided"


@dataclass
class FixedBounds:
    L_dual: float = np.nan
    L_primal: float = np.nan
    U_primal: float = np.nan
    U_dual: float = np.nan
    status: str = MISMATCH
    witness_min: np.ndarray | None = None
    witness_max: np.ndarray | None = None
    infeasible: bool = True
    milp_status_min: int | None = None
    milp_status_max: int | None = None
    retries: int = 0
    dual_bump: float = 0.
    primal_bump: float = 0.
    inherited_dual: bool = False
    reused_witness: bool = False

    @property
    def W_dual(self):
        return self.U_dual - self.L_dual

    @property
    def W_primal(self):
        return self.U_primal - self.L_primal

    @property
    def bounds(self):
        return self.L_dual, self.L_primal, self.U_primal, self.U_dual


def _D(g, y):
    return int(np.count_nonzero(y[g.edges_u] != y[g.edges_v])) / g.m - g.hmix_table[int(y.sum())]


def _exact(lo, hi, yl, yu, tol=TOL):
    return FixedBounds(lo, lo, hi, hi, classify(lo, lo, hi, hi, tol), yl, yu, False)


def _counts(z, y):
    return int(np.count_nonzero(z > y)), int(np.count_nonzero(z < y))


def _allowed(fp, fn, a, b, exact, total):
    if total is not None and fp + fn > total:
        return False
    return (fp == a and fn == b) if exact else (fp <= a and fn <= b)


def _enumerate(g, base, pos, neg, a, b, exact, total, limit):
    """Enumerate only affordable flip sets. Cache (labels, D) across nested prefixes."""
    a, b = min(a, len(pos)), min(b, len(neg))
    pairs = []
    size = 0
    for i in ([a] if exact else range(a + 1)):
        for j in ([b] if exact else range(min(b, total - i) + 1)):
            count = math.comb(len(pos), i) * math.comb(len(neg), j)
            size += count
            if size > limit:
                return None
            pairs.append((i, j, count))
    labels = np.tile(base, (size, 1))
    d = np.empty(size)
    start = 0
    # Flipping both ends cancels two single-vertex gains, including their sign.
    sign = 1 - 2 * (base[g.edges_u] != base[g.edges_v]).astype(np.int32)
    gain = np.bincount(g.edges_u, sign, g.n) + np.bincount(g.edges_v, sign, g.n)
    adj = np.zeros((g.n, g.n), np.int8)
    adj[g.edges_u, g.edges_v] = adj[g.edges_v, g.edges_u] = sign
    h0, k0 = int((sign < 0).sum()), int(base.sum())
    for i, j, count in pairs:
        x = np.array(list(itertools.combinations(pos, i)), dtype=np.int32)
        y = np.array(list(itertools.combinations(neg, j)), dtype=np.int32)
        block = labels[start:start + count]
        ids = np.hstack((np.repeat(x, len(y), axis=0), np.tile(y, (len(x), 1))))
        block[np.arange(count)[:, None], ids] ^= 1
        if (i + j)**2 < g.m and (i + j) <= 16:
            h = h0 + gain[ids].sum(axis=1)
            for t in range(1, i + j):
                h -= 2 * adj[ids[:, :t], ids[:, t, None]].sum(axis=1)
        else:
            h = np.empty(count)
            for off in range(0, count, 512):
                chunk = block[off:off+512]
                h[off:off+len(chunk)] = np.count_nonzero(chunk[:, g.edges_u] != chunk[:, g.edges_v], axis=1)
        d[start:start+count] = h / g.m - g.hmix_table[k0 - i + j]
        start += count
    assert start == size and size
    return labels, d


def _from_states(states, mask, fixed, tol=TOL):
    labels, d = states
    ids = np.arange(len(d))
    for v, value in zip(np.flatnonzero(mask), fixed):
        ids = ids[labels[ids, v] == value]
    if not len(ids):
        return FixedBounds()
    lo, hi = ids[d[ids].argmin()], ids[d[ids].argmax()]
    return _exact(d[lo], d[hi], labels[lo].copy(), labels[hi].copy(), tol)


def _warm(g, base, pos, neg, a, b, exact, total, sense):
    """Feasible greedy flips and same-class exchanges restricted to unverified vertices."""
    y = base.copy()
    avail = np.zeros(g.n, bool)
    avail[pos] = avail[neg] = True
    k = int(y.sum())
    fp = fn = 0
    gain = g.degree - 2 * np.bincount(
        np.r_[g.edges_u, g.edges_v], np.tile(y[g.edges_u] != y[g.edges_v], 2), g.n)
    for step in range(total):
        allowed = avail & np.where(base == 1, fp < a, fn < b)
        if not allowed.any():
            break
        delta = np.where(y == 1, g.hmix_table[max(0, k-1)], g.hmix_table[min(g.n, k+1)])
        cost = sense * (gain - g.m * (delta - g.hmix_table[k]))
        v = np.where(allowed, cost, np.inf).argmin()
        if not exact and cost[v] >= -1e-11:
            break
        nb = g.adj[v]
        gain[nb] -= 2 * (1 - 2 * (y[nb] != y[v]).astype(int))
        gain[v] *= -1
        fp += int(y[v])
        fn += 1 - int(y[v])
        k += 1 - 2 * int(y[v])
        y[v] ^= 1
        avail[v] = False
    assert _allowed(fp, fn, a, b, exact, total)
    adjacent = np.zeros((g.n, g.n), np.int8)
    adjacent[g.edges_u, g.edges_v] = adjacent[g.edges_v, g.edges_u] = 2
    for _ in range(8):
        best, change = 0, None
        for group in (pos, neg):
            i = group[y[group] == 1]
            j = group[y[group] == 0]
            if not len(i) or not len(j):
                continue
            # Adjacent opposite labels lose their shared edge twice in the single gains.
            score = gain[i, None] + gain[j]
            if sense == 1 and score.min() >= best:
                continue
            if sense == -1 and -score.max() - 2 >= best:
                continue
            score += adjacent[i[:, None], j]
            score *= sense
            r, c = np.unravel_index(score.argmin(), score.shape)
            if score[r, c] < best:
                best, change = score[r, c], (i[r], j[c])
        if change is None:
            break
        for v in change:
            nb = g.adj[v]
            gain[nb] -= 2 * (1 - 2 * (y[nb] != y[v]).astype(int))
            gain[v] *= -1
            y[v] ^= 1
    return _D(g, y), y


def _outer(g, base, free, pos, neg, a, b, exact, total):
    """Cardinality-specific cut bounds, also valid before HiGHS finds an incumbent."""
    u, v = g.edges_u, g.edges_v
    cut = base[u] != base[v]
    both = free[u] & free[v]
    def degree(mask):
        return np.bincount(np.r_[u[mask], v[mask]], minlength=g.n)

    gain = g.degree - 2*degree(cut)
    same, diff = degree(both & ~cut), degree(both & cut)
    pinned = ~(free[u] | free[v])
    fixed_cut = int((cut & pinned).sum())
    # Each free vertex must disagree with one of its two pinned neighbor groups.
    single = free[u] ^ free[v]
    n0 = degree(single & (np.where(free[u], base[v], base[u]) == 0))[free]
    n1 = degree(single)[free] - n0
    floor = fixed_cut + int(np.minimum(n0, n1).sum())
    ceiling = fixed_cut + int(np.maximum(n0, n1).sum()) + int(both.sum())
    # In the sum of single gains a doubly flipped edge is counted twice.
    # Bound the correction by charging one unit at each incident flipped vertex.
    def prefixes(nodes, cap, opposite):
        cost = gain[nodes] - np.minimum(same[nodes], max(0, cap-1))
        benefit = gain[nodes] + np.minimum(diff[nodes], min(opposite, total-1))
        return np.r_[0, np.cumsum(np.sort(cost))], np.r_[0, np.cumsum(np.sort(benefit)[::-1])]

    pl, ph = prefixes(pos, a, b)
    nl, nh = prefixes(neg, b, a)
    if exact:
        i, j = np.array([a]), np.array([b])
    else:
        i, j = np.nonzero(np.arange(a+1)[:, None] + np.arange(b+1) <= total)
    k = int(base.sum()) - i + j
    low = np.maximum(floor, int(cut.sum()) + pl[i] + nl[j])
    high = np.minimum(ceiling, int(cut.sum()) + ph[i] + nh[j])
    top_deg = np.r_[0, np.sort(g.degree)[::-1].cumsum()]
    high = np.minimum(high, np.minimum(k*(g.n-k), top_deg[np.minimum(k, g.n-k)]))
    assert np.all(low <= high)
    return float((low/g.m - g.hmix_table[k]).min()), float((high/g.m - g.hmix_table[k]).max())


def _model(g, base, free, pos, neg, a, b, exact, total):
    """Eliminate fixed vertices. Scale D to an integer objective for safe lattice rounding."""
    idx = np.full(g.n, -1, dtype=int)
    ids = np.flatnonzero(free)
    n = len(ids)
    idx[ids] = np.arange(n)
    u, v = g.edges_u, g.edges_v
    both = free[u] & free[v]
    neither = ~(free[u] | free[v])
    single = ~(both | neither)
    fv = np.where(free[u[single]], u[single], v[single])
    yfix = base[np.where(free[u[single]], v[single], u[single])].astype(int)
    hconst = int(np.count_nonzero(base[u[neither]] != base[v[neither]]) + yfix.sum())
    u, v = idx[u[both]], idx[v[both]]
    m = len(u)
    k0 = int(base.sum())
    ks = np.array([k0 - a + b]) if exact else np.arange(k0 - a, k0 + b + 1)
    nb = len(ks) if len(ks) > 1 else 0
    width = n + m + nb
    q = g.n * (g.n - 1) // 2
    scale = math.lcm(g.m, q)
    edge = scale // g.m
    mix = ks * (g.n - ks) * (scale // q)
    c = np.zeros(width)
    c[:n] = edge * np.bincount(idx[fv], 1 - 2*yfix, n)
    c[n:n+m] = edge
    offset = hconst * edge
    if nb:
        c[n+m:] = -mix
    else:
        offset -= int(mix[0])
    integral = np.ones(width, np.uint8)
    integral[n:n+m] = 0
    rr, cc, vv, lower, upper = [], [], [], [], []

    def rows(cols, coeff, lb, ub):
        cols = np.asarray(cols)
        count = len(cols)
        if not count:
            return
        start = sum(map(len, lower))
        rr.append(np.repeat(np.arange(start, start + count), cols.shape[1]))
        cc.append(cols.ravel())
        vv.append(np.broadcast_to(coeff, cols.shape).ravel())
        lower.append(np.full(count, lb))
        upper.append(np.full(count, ub))

    if len(pos):
        rows(idx[pos][None, :], 1, len(pos) - a, len(pos) - a if exact else len(pos))
    if len(neg):
        rows(idx[neg][None, :], 1, b if exact else 0, b)
    if not exact and total < a + b:
        rows(np.arange(n)[None, :], 1 - 2*base[ids], -np.inf, total - len(pos))
    if nb:
        t = np.arange(n+m, width)
        rows(t[None, :], 1, 1, 1)
        fixed_k = int(base[~free].sum())
        rows(np.r_[np.arange(n), t][None, :], np.r_[np.ones(n), fixed_k - ks], 0, 0)
    e = np.arange(n, n+m)
    triples = np.column_stack((u, v, e))
    for co, rhs in (((1, -1, -1), 0), ((-1, 1, -1), 0),
                    ((-1, -1, 1), 0), ((1, 1, 1), 2)):
        rows(triples, co, -np.inf, rhs)
    if m >= 3 and m <= 400:
        tri = g.triangles
        tri = tri[both[tri].all(axis=1)]
        if len(tri) > 320:
            tri = tri[np.linspace(0, len(tri)-1, 320, dtype=int)]
        rows((np.cumsum(both) + n - 1)[tri], 1, -np.inf, 2)
    lb, ub = np.concatenate(lower), np.concatenate(upper)
    A = csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                   shape=(len(lb), width))
    return c, integral, LinearConstraint(A, lb, ub), offset, scale, ids


def solve_bounds_fixed(g: ident.FieldGraph, z, b_fp, b_fn, fixed_mask=None, y_fixed=None,
                       exact_counts=False, b_total=None, time_limit=1.5, tol=TOL,
                       *, force_milp=False):
    """Min/max D over the fixed-subset inverse confusion set, without reading g.y_true.

    y_fixed contains only the revealed labels in increasing vertex order. Exact
    FP and FN imply their sum. An optional total budget is always an upper cap.
    """
    z = np.asarray(z)
    mask = np.zeros(g.n, bool) if fixed_mask is None else np.asarray(fixed_mask)
    fixed = np.asarray([] if y_fixed is None else y_fixed)
    if (z.shape != (g.n,) or mask.shape != z.shape or mask.dtype != bool or
            fixed.shape != (int(mask.sum()),) or not np.isin(z, (0, 1)).all() or
            not np.isin(fixed, (0, 1)).all() or not g.m or time_limit <= 0):
        raise ValueError("Expected a nonempty graph, binary calls, boolean mask and y[mask]")
    if any(v is not None and int(v) != v for v in (b_fp, b_fn, b_total)):
        raise ValueError("Budgets must be integer counts")
    z = z.astype(np.int8, copy=False)
    fp, fn = _counts(z[mask], fixed)
    free = ~mask
    pos, neg = np.flatnonzero(free & (z == 1)), np.flatnonzero(free & (z == 0))
    a, b = int(b_fp) - fp, int(b_fn) - fn
    total = int(free.sum()) if b_total is None else int(b_total) - fp - fn
    if (min(a, b, total) < 0 or
            (exact_counts and (a > len(pos) or b > len(neg) or a + b > total))):
        return FixedBounds()
    base = z.copy()
    base[mask] = fixed
    # Only after testing for mismatch, remove redundant inequalities and forced variables.
    a, b = min(a, len(pos), total), min(b, len(neg), total)
    for group, budget in ((pos, a), (neg, b)):
        if budget == 0 or (exact_counts and budget == len(group)):
            free[group] = False
            if budget:
                base[group] ^= 1
                total -= budget
    if not free.any():
        d = _D(g, base)
        return _exact(d, d, base, base.copy(), tol)
    if not free[pos].any():
        a, pos = 0, pos[:0]
    if not free[neg].any():
        b, neg = 0, neg[:0]
    total = min(total, a + b)
    if not force_milp:
        states = _enumerate(g, base, pos, neg, a, b, exact_counts, total, 4096)
        if states is not None:
            return _from_states(states, np.zeros(g.n, bool), [], tol)
    args = (g, base, free, pos, neg, a, b, exact_counts, total)
    outer, outer_hi = _outer(*args)
    model = None
    lp_data = None

    def _lp_bounds():
        nonlocal model, lp_data
        if model is None:
            model = _model(*args)
        if lp_data is None:
            c, _, constraints, offset, scale, _ = model
            A = constraints.A.tocsr()
            lb_c, ub_c = constraints.lb, constraints.ub
            eq = lb_c == ub_c
            hi_m = (~eq) & np.isfinite(ub_c)
            lo_m = (~eq) & np.isfinite(lb_c)
            A_ub = vstack([A[hi_m], -A[lo_m]]) if (hi_m.any() or lo_m.any()) else None
            b_ub = np.concatenate([ub_c[hi_m], -lb_c[lo_m]]) if (hi_m.any() or lo_m.any()) else None
            A_eq = A[eq] if eq.any() else None
            b_eq = ub_c[eq] if eq.any() else None
            lp_data = (c, A_ub, b_ub, A_eq, b_eq, offset, scale)
        c, A_ub, b_ub, A_eq, b_eq, offset, scale = lp_data
        out_lp = []
        for sgn in (1, -1):
            r = linprog(sgn * c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0., 1.), method="highs")
            if r.success and np.isfinite(r.fun):
                # Do NOT ceil() floating-point LP optima on large LCM scales; subtract 1e-9 safety margin.
                val_lp = (sgn * r.fun + offset) / scale - sgn * 1e-9
                out_lp.append(val_lp)
            else:
                out_lp.append(outer if sgn == 1 else outer_hi)
        return max(outer, out_lp[0]), min(outer_hi, out_lp[1])

    lp_best, yl = _warm(g, base, pos, neg, a, b, exact_counts, total, 1)
    up_best, yu = _warm(g, base, pos, neg, a, b, exact_counts, total, -1)
    if lp_best > up_best:
        lp_best, up_best, yl, yu = up_best, lp_best, yu, yl
    ld, ud = outer, outer_hi
    sl = su = None
    n_free = int(free.sum())
    b_eff = min(total, a + b)

    if not force_milp:
        if abs(ld - lp_best) < 1e-12:
            ld = lp_best
        if abs(ud - up_best) < 1e-12:
            ud = up_best
        if ld < lp_best - 1e-12 or ud > up_best + 1e-12:
            l_lp, u_lp = _lp_bounds()
            if l_lp <= lp_best + 1e-8:
                ld = max(ld, min(l_lp, lp_best))
            if u_lp >= up_best - 1e-8:
                ud = min(ud, max(u_lp, up_best))
            if abs(ld - lp_best) < 1e-12:
                ld = lp_best
            if abs(ud - up_best) < 1e-12:
                ud = up_best

    def _run_milp(sense, best, y, dual):
        nonlocal model
        if model is None:
            model = _model(*args)
        c, integrality, constraints, offset, scale, ids = model
        res = milp(sense*c, integrality=integrality, bounds=Bounds(0., 1.),
                   constraints=constraints,
                   options={"time_limit": float(time_limit), "mip_rel_gap": 0.})
        if res.status not in (0, 1):
            raise RuntimeError(f"{g.field}: feasible MILP returned {res.status}, {res.message}")
        if res.x is not None:
            sol = base.copy()
            sol[ids] = np.rint(res.x[:len(ids)]).astype(np.int8)
            if not _allowed(*_counts(z, sol), b_fp, b_fn, exact_counts, b_total):
                raise AssertionError("Invalid HiGHS witness")
            val = _D(g, sol)
            if sense*(val-best) < 0:
                best, y = val, sol
        assert _allowed(*_counts(z, y), b_fp, b_fn, exact_counts, b_total)
        assert np.array_equal(y[mask], fixed)
        raw = getattr(res, "mip_dual_bound", None)
        if raw is not None and np.isfinite(raw):
            if scale <= 10000:
                bound = (sense * math.ceil(raw - max(1e-5, 1e-8 * abs(raw))) + offset) / scale
            else:
                bound = (sense * raw + offset) / scale - sense * 1e-9
            if sense*(bound - best) > 1e-7:
                raise AssertionError((g.field, bound, best, res.status))
            bound = min(bound, best) if sense == 1 else max(bound, best)
            dual = max(dual, bound) if sense == 1 else min(dual, bound)
        elif res.status == 0 and res.x is not None:
            dual = best
        if abs(dual-best) < 1e-12:
            dual = best
        assert sense*(dual-best) <= 0
        return dual, best, y, int(res.status)

    st_lp = classify(ld, lp_best, up_best, ud, tol)
    # Escalate to MILP if forced, status is undecided, or a tiny/very-low-budget graph still has >0.02 LP gap.
    need_min = force_milp or (ld < lp_best - 1e-12 and (
        st_lp == "undecided"
        or (lp_best - ld > 0.02 and (n_free <= 16 or b_eff <= 4))
    ))
    need_max = force_milp or (ud > up_best + 1e-12 and (
        st_lp == "undecided"
        or (ud - up_best > 0.02 and (n_free <= 16 or b_eff <= 4))
    ))
    if need_min:
        ld, lp_best, yl, sl = _run_milp(1, lp_best, yl, ld)
    if need_max:
        ud, up_best, yu, su = _run_milp(-1, up_best, yu, ud)
    lp, up = lp_best, up_best
    if lp > up:  # Two timed-out directions can return their witnesses in reverse order.
        lp, up, yl, yu = up, lp, yu, yl
    assert ld <= lp <= up <= ud
    return FixedBounds(ld, lp, up, ud, classify(ld, lp, up, ud, tol), yl, yu, False, sl, su)


def _niche_graph(core, site, gx, gy, cells, dmin):
    xy = cells[["x_um", "y_um"]].to_numpy(float)
    u, v, dist = ident.build_edges(xy, d_min=dmin)
    n, m = len(cells), len(u)
    inc = [[] for _ in range(n)]
    for j, (a, b) in enumerate(zip(u.tolist(), v.tolist())):
        inc[a].append((b, j))
        inc[b].append((a, j))
    adj = [np.array([j for j, _ in edges], np.int32) for edges in inc]
    degree = np.array(list(map(len, adj)), np.int32)
    y = (cells.role == "T").to_numpy(np.int8)
    cid = cells.cid.to_numpy(np.int64)
    ties = np.array([seed((core, int(i))) for i in cid], np.uint64)
    return ident.FieldGraph(NICHE, core, core, f"{core}_{gx}_{gy}", site, False, False,
                            n, m, u, v, dist, degree, adj, inc, y, ties, {}, xy, cid)


def load_niche():
    root = R38_RESULTS.parent / "data" / "niche"
    cores = pd.read_csv(root / "cores.csv").set_index("core", verify_integrity=True)
    assert cores.site.value_counts().to_dict() == {"LUAD": 10, "LUSC": 10}
    cells = pd.read_csv(root / "cells.csv.gz", float_precision="round_trip")
    assert set(cells.core) == set(cores.index)
    include = cells.inside.eq(True) & (cells.role.eq("T") | (cells.role.eq("C") & cells.ck0.eq(1)))
    cells = cells.loc[include].copy()
    cells["gx"] = np.floor(cells.x_um / 96.6).astype(int)
    cells["gy"] = np.floor(cells.y_um / 96.6).astype(int)
    primary, comparison = [], []
    for core, frame in cells.groupby("core", sort=True):
        tiles = frame.groupby(["gx", "gy"], sort=False)
        order = sorted(tiles.indices, key=lambda key: seed((core, int(key[0]), int(key[1]))))
        selected = 0
        for gx, gy in order:
            tile = tiles.get_group((gx, gy))
            k = int(tile.role.eq("T").sum())
            if min(k, len(tile) - k) < 2:
                continue
            args = (core, cores.at[core, "site"], gx, gy, tile)
            comp = _niche_graph(*args, 8.)
            if not comp.m:
                continue
            main = _niche_graph(*args, 0.)
            assert main.m >= comp.m
            primary.append(main)
            comparison.append(comp)
            selected += 1
            if selected == 15:
                break
        assert selected, f"No eligible lung field in {core}"
    assert len({g.core for g in primary}) == 20
    return primary, comparison


def scores_for(g, regime):
    if regime == "actual_T":
        s = g.scores[regime]
    elif regime == "vm_CD3":
        raw = g.scores[regime]
        s = (raw - raw.mean()) / (raw.std() or 1.)
    else:
        # Gaussian class means +/- Phi^{-1}(accuracy). Both noises have unit marginal
        # variance. Keep the same innovation for every tier, correlation and audit.
        _, tier, noise = regime.split("_", 2)
        eps = np.random.default_rng(seed(("m6_noise", g.study, g.field))).standard_normal(g.n)
        if noise == "spatial_corr":
            cov = .35*np.eye(g.n) + .65*np.exp(-cdist(g.xy, g.xy)/20.)
            eps = np.linalg.cholesky(cov) @ eps
        elif noise != "iid":
            raise ValueError(regime)
        s = (2.*g.y_true - 1.) * ndtri(int(tier) / 100.) + eps
    assert np.isfinite(s).all()
    return s


def patient_splits(graphs):
    study, = {g.study for g in graphs}
    rng = np.random.default_rng(seed((study, 0)))
    patients = rng.permutation(sorted({g.patient for g in graphs}))
    for fold, test in enumerate(np.array_split(patients, 5)):
        other = rng.permutation(patients[~np.isin(patients, test)])
        # Keep the +inf calibration atom out of rank ceil(.9 * (n_cal + 1)).
        n_train = min(len(other) // 2, len(other) - 9) if len(other) >= 12 else len(other) // 2
        train, cal, test = set(other[:n_train]), set(other[n_train:]), set(test)
        assert not (train & test or cal & test or train & cal)
        assert train | cal | test == set(patients)
        yield fold, train, cal, test


def _youden(s, y):
    """Largest observed threshold maximizing sensitivity minus FPR, including ties."""
    i = np.argsort(-s, kind="stable")
    ends = np.flatnonzero(np.r_[s[i][1:] != s[i][:-1], True])
    tp = y[i].cumsum()[ends]
    fp = ends + 1 - tp
    if not 0 < tp[-1] < len(y):
        raise ValueError("Youden threshold needs both classes in inner training")
    return float(s[i[ends[(tp*fp[-1] - fp*tp[-1]).argmax()]]])


@dataclass
class Prediction:
    z: np.ndarray
    p: np.ndarray
    fold: int
    n_train: int
    n_cal: int
    rank: int
    tau: float
    q_total: Fraction
    q_worst: Fraction


def predict_fold(graphs, scores, split):
    fold, train, cal, test = split
    training = [g for g in graphs if g.patient in train]
    s = np.concatenate([scores[g.field] for g in training])
    y = np.concatenate([g.y_true for g in training])
    tau = _youden(s, y)
    scale = np.abs(s - tau).std() or 1.

    def features(x):
        return np.column_stack((np.abs(x-tau)/scale, x >= tau))

    err = (s >= tau) != y
    model = None
    if err.any() and not err.all():
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(penalty="l2", C=1., solver="lbfgs", max_iter=500,
                                   tol=1e-9).fit(features(s), err)
    # Fractions avoid off-by-one floors when q*n is mathematically integral.
    tot, worst = defaultdict(Fraction), defaultdict(Fraction)
    for g in graphs:
        if g.patient not in cal:
            continue
        z = (scores[g.field] >= tau).astype(np.int8)
        k = int(z.sum())
        fp, fn = _counts(z, g.y_true)
        tot[g.patient] = max(tot[g.patient], Fraction(fp+fn, g.n))
        worst[g.patient] = max(worst[g.patient], Fraction(fp, max(1, k)),
                               Fraction(fn, max(1, g.n-k)))
    assert set(tot) == set(worst) == cal
    rank = (9 * (len(cal) + 1) + 9) // 10

    def quantile(values):
        # The extra split-conformal atom is +inf. Both scores have known supremum 1.
        return Fraction(1) if rank > len(cal) else sorted(values.values())[rank-1]

    q_total, q_worst = quantile(tot), quantile(worst)
    out = {}
    for g in graphs:
        if g.patient not in test:
            continue
        raw = scores[g.field]
        z = (raw >= tau).astype(np.int8)
        if model is None:
            p = np.full(g.n, (err.sum()+.5)/(len(err)+1))
        else:
            p = np.clip(model.predict_proba(features(raw))[:, 1], 1e-15, 1.-1e-15)
        assert ((p > 0) & (p < 1)).all()
        out[g.field] = Prediction(z, p, fold, len(train), len(cal), rank, tau, q_total, q_worst)
    return out


def _regimes(study):
    if study == NICHE:
        return tuple(f"sim_{tier}_{noise}" for tier in (90, 95) for noise in ("iid", "spatial_corr"))
    real = ("actual_T", "vm_CD3") if study in ("Orion", "Haist") else ("vm_CD3",)
    return real + ("sim_95_iid", "sim_95_spatial_corr")


def _modes(study, regime):
    include_worst = study != NICHE and (regime.startswith("sim_95_") or
                                        (study == "Orion" and regime == "actual_T"))
    return (EXACT, TOTAL, WORST) if include_worst else (EXACT, TOTAL)


def _n_random(study, regime):
    return 10 if study == NICHE or (study == "Orion" and regime == "actual_T") else 5


def _budget(g, pred, mode):
    k = int(pred.z.sum())
    if mode == EXACT:
        return (*_counts(pred.z, g.y_true), True, None)
    if mode == TOTAL:
        budget = math.floor(pred.q_total * g.n)
        return min(k, budget), min(g.n-k, budget), False, budget
    if mode == WORST:
        return (math.floor(pred.q_worst * max(k, 1)),
                math.floor(pred.q_worst * max(g.n-k, 1)), False, None)
    raise ValueError(mode)


def rankings(u, v, degree, ties, z, p, key, n_random):
    """Only observed arrays and a label-free field key enter the policy."""
    cut = z[u] != z[v]
    gain = degree - 2*np.bincount(np.r_[u[cut], v[cut]], minlength=len(z))
    orders = {
        ("graph_risk", 0): np.lexsort((ties, -p, -degree*p, -np.abs(gain)*p)),
        ("degree_only", 0): np.lexsort((ties, -degree)),
        ("uncertainty_only", 0): np.lexsort((ties, -p)),
    }
    for j in range(n_random):
        rng = np.random.default_rng(seed(("m6_random", key, j)))
        orders["random", j] = rng.permutation(len(z))
    return orders


def _orders(g, pred, regime):
    return rankings(g.edges_u, g.edges_v, g.degree, g.ties, pred.z, pred.p,
                    (g.study, g.field), _n_random(g.study, regime))


def _sizes(n):
    return tuple(int(np.floor(f*n + .5)) for f in FRACTIONS)


def _prefixes(order):
    mask = np.zeros(len(order), bool)
    for count in _sizes(len(order)):
        mask[order[:count]] = True
        yield mask.copy()


def _cohorts(graphs):
    for study in dict.fromkeys(g.study for g in graphs):
        fields = [g for g in graphs if g.study == study]
        assert len({g.field for g in fields}) == len(fields)
        for regime in _regimes(study):
            scores = {g.field: scores_for(g, regime) for g in fields}
            yield study, fields, regime, scores


def prepare(graphs):
    """One fit per fold/regime, shared across audit policies and budget modes."""
    jobs = []
    for study, fields, regime, scores in _cohorts(graphs):
        folds = {}
        for split in patient_splits(fields):
            pred = predict_fold(fields, scores, split)
            assert not folds.keys() & pred.keys()
            folds.update(pred)
        assert len(folds) == len(fields)
        for g in fields:
            jobs.append((g, regime, folds[g.field]))
    return jobs


def _verify(result, g, z, budget, mask, covered):
    if result.infeasible:
        assert not covered and result.status == MISMATCH
        return
    ld, lp, up, ud = result.bounds
    assert ld <= lp <= up <= ud
    if covered:
        assert ld - 1e-8 <= _D(g, g.y_true) <= ud + 1e-8
    for val, witness in ((lp, result.witness_min), (up, result.witness_max)):
        assert _allowed(*_counts(z, witness), *budget)
        assert np.array_equal(witness[mask], g.y_true[mask])
        assert abs(val - _D(g, witness)) < 1e-11


def _brute_checks(graphs, tl):
    small = [g for g in graphs if 8 <= g.n <= 12 and 2 <= g.y_true.sum() <= g.n-2]
    rng = np.random.default_rng(seed("m6_brute"))
    rows = []
    for idx in rng.choice(len(small), size=20, replace=False):
        g = small[idx]
        states, _, d, _ = ident.brute_force_all_states(g)
        y = g.y_true
        # Leave a correct and an erroneous call of each predicted class free even at 50%.
        a, b = rng.choice(np.flatnonzero(y == 0), 2, replace=False)
        c, e = rng.choice(np.flatnonzero(y == 1), 2, replace=False)
        order = rng.permutation(np.setdiff1d(np.arange(g.n), [a, b, c, e]))
        z = y.copy()
        z[[a, c]] ^= 1
        z[order[::3]] ^= 1
        fp, fn = _counts(z, y)
        fps = (states < z).sum(axis=1)
        fns = (states > z).sum(axis=1)
        for exact in (True, False):
            total = fp + fn
            budget = (fp, fn, True, None) if exact else (total, total, False, total)
            ok = (fps == fp) & (fns == fn) if exact else (fps + fns <= total)
            for frac in (0., .20, .50):
                mask = np.zeros(g.n, bool)
                mask[order[:int(np.floor(g.n*frac+.5))]] = True
                ds = d[ok & (states[:, mask] == y[mask]).all(axis=1)]
                expected = np.repeat([ds.min(), ds.max()], 2)
                kw = dict(b_fp=budget[0], b_fn=budget[1], exact_counts=exact, b_total=budget[-1],
                          fixed_mask=mask, y_fixed=y[mask], time_limit=tl)
                result = solve_bounds_fixed(g, z, force_milp=True, **kw)
                fast = solve_bounds_fixed(g, z, **kw)
                assert (result.milp_status_min, result.milp_status_max) == (0, 0)
                for r in (result, fast):
                    _verify(r, g, z, budget, mask, True)
                errors = np.abs(np.asarray(result.bounds) - expected)
                fast_error = np.max(np.abs(np.asarray(fast.bounds) - expected))
                assert max(errors.max(), fast_error) < 1e-11, (g.field, kw, result.bounds, expected)
                rows.append(dict(check="milp_vs_brute", study=g.study, field=g.field, n=g.n,
                                 n_states=len(d), feasible_states=len(ds), exact_counts=exact,
                                 reveal_frac=frac, max_abs_error=errors.max(), fast_error=fast_error,
                                 **dict(zip(("err_L_dual", "err_L_primal", "err_U_primal", "err_U_dual"),
                                            errors)), status=result.status, passed=True))
        mask = np.ones(g.n, bool)
        full = solve_bounds_fixed(g, z, fp, fn, mask, y, True)
        assert full.bounds == (_D(g, y),) * 4
        for name, v, budget in (("fp_excess", [a], (0, fn, False, None)),
                                ("fn_excess", [c], (fp, 0, False, None)),
                                ("total_excess", [a, c], (fp, fn, False, 1)),
                                ("exact_fp_short", range(g.n), (fp+1, fn, True, None)),
                                ("exact_fn_short", range(g.n), (fp, fn+1, True, None))):
            mask = np.zeros(g.n, bool)
            mask[v] = True
            r = solve_bounds_fixed(g, z, budget[0], budget[1], mask, y[mask], *budget[2:])
            assert r.infeasible and r.status == MISMATCH
            rows.append(dict(check=name, study=g.study, field=g.field, n=g.n,
                             status=r.status, passed=True))
    return rows


def _leak_checks(graphs):
    rows = []
    for study, fields, regime, scores in _cohorts(graphs):
        tested = set()
        calibration = {}
        full_budget_small_cal = False
        counts = defaultdict(int)
        for split in patient_splits(fields):
            test = split[3]
            assert not tested & test
            tested.update(test)
            # Freeze observations (also for synthetic scores) BEFORE inverting the whole test fold.
            inverted = [replace(g, y_true=1-g.y_true) if g.patient in test else g for g in fields]
            original = predict_fold(fields, scores, split)
            full_budget_small_cal |= any(p.rank > p.n_cal for p in original.values())
            assert original and not full_budget_small_cal, (study, regime, split[0])
            calibration[split[0]] = len(split[2])
            changed = predict_fold(inverted, scores, split)
            for g, h in zip(fields, inverted):
                if g.patient not in test:
                    continue
                p, q = original[g.field], changed[g.field]
                assert (p.tau, p.q_total, p.q_worst) == (q.tau, q.q_total, q.q_worst)
                assert p.z.tobytes() == q.z.tobytes() and p.p.tobytes() == q.p.tobytes()
                before, after = _orders(g, p, regime), _orders(h, q, regime)
                assert before.keys() == after.keys()
                for key, order in before.items():
                    assert order.tobytes() == after[key].tobytes()
                    prev = np.zeros(g.n, bool)
                    for size, ma, mb in zip(_sizes(g.n), _prefixes(order), _prefixes(after[key])):
                        assert ma.tobytes() == mb.tobytes()
                        assert ma.sum() == size and ma[prev].all()
                        prev = ma
                    counts[key[0]] += 1
        assert tested == {g.patient for g in fields} and set(counts) == set(STRATEGIES)
        assert len(calibration) == 5
        for strategy, count in counts.items():
            assert count == len(fields) * (_n_random(study, regime) if strategy == "random" else 1)
            rows.append(dict(check="test_labels_inverted", regime=regime, study=study, strategy=strategy,
                             n_folds=len(calibration), n_cal_min=min(calibration.values()),
                             n_cal_max=max(calibration.values()), full_budget_small_cal=full_budget_small_cal,
                             n_units=len(tested), n_fields=len(fields), n_orders=count,
                             n_subsets=count * len(FRACTIONS), passed=True))
    return rows


def _save(frame, name):
    dest = RESULTS / name
    assert name.startswith("m6_") and dest.parent == RESULTS
    assert name.endswith((".csv", ".csv.gz")) and not dest.is_symlink()
    frame.to_csv(dest, mode="w", index=False)


def run_checks(tl):
    start = time.perf_counter()
    graphs = ident.load_fields()
    assert len(graphs) == 686 and len({(g.study, g.patient) for g in graphs}) == 112
    primary, _ = load_niche()
    brute = pd.DataFrame(_brute_checks(graphs, tl))
    leakage = pd.DataFrame(_leak_checks(graphs + primary))
    for _, train, cal, _ in patient_splits(primary):
        assert (len(train), len(cal)) == (7, 9)
    # Test missing and unreachable sentinels, an undecided interval and equality at B=2.
    probe = pd.DataFrame(dict(n=[20]*4, graph=["0-20um"]*4, core=["a","a","b","b"],
                              r_zero=[-1,3,2,4], r_zero_lb=[21,1,2,4],
                              r_zero_method=["unreachable","undecided","bnb","bnb"],
                              r_zero_exact=[True,False,True,True]))
    bounds = _phase_counts(probe, "r_zero", 90)
    assert (bounds["cert_lb"], bounds["cert_ub"], bounds["n_undecided"]) == (.5,.75,1)
    probe.loc[0, ["r_zero_lb", "r_zero_method", "r_zero_exact"]] = [1, "undecided", False]
    bounds = _phase_counts(probe, "r_zero", 90)
    assert (bounds["cert_lb"], bounds["cert_ub"], bounds["n_undecided"]) == (.25,.5,1)
    checks = pd.concat([brute, leakage], ignore_index=True)
    assert checks.passed.all()
    assert set(leakage.study) == {*STUDIES, NICHE}
    assert not leakage.full_budget_small_cal.any()
    _save(checks, "m6_bruteforce_checks.csv")
    print(f"PASS {len(checks)} checks, full_budget_small_cal=False on all 5 folds of "
          + ", ".join((*STUDIES, NICHE)), flush=True)
    print(f"PASS {brute.max_abs_error.count()} MILP vs exhaustive, "
          f"max error {brute.max_abs_error.max():.3g}, {brute.status.eq(MISMATCH).sum()} mismatches, "
          f"{len(primary)} niche fields, {leakage.n_orders.sum()} rankings, "
          f"{leakage.n_subsets.sum()} subsets ({time.perf_counter()-start:.3f}s)", flush=True)


# Bounds propagate only by set inclusion. A parent's outer bounds hold for all
# children, and every child's feasible witness is also feasible for its parent.
def _inherit_outer(child, parent):
    if child.L_dual < parent.L_dual or child.U_dual > parent.U_dual:
        child.inherited_dual = True
        child.L_dual = max(child.L_dual, parent.L_dual)
        child.U_dual = min(child.U_dual, parent.U_dual)
        assert child.L_dual <= child.L_primal + 1e-11 and child.U_dual >= child.U_primal - 1e-11
        child.L_dual = min(child.L_dual, child.L_primal)
        child.U_dual = max(child.U_dual, child.U_primal)


def _inherit_inner(parent, child):
    if child.L_primal < parent.L_primal:
        parent.L_primal, parent.witness_min = child.L_primal, child.witness_min
        parent.reused_witness = True
    if child.U_primal > parent.U_primal:
        parent.U_primal, parent.witness_max = child.U_primal, child.witness_max
        parent.reused_witness = True


def _paths(g, z, budget, orders, tl, unrestricted_cache=None):
    """Solve each distinct mask once, including the common empty prefix."""
    a, b, exact, total = budget
    covered = _allowed(*_counts(z, g.y_true), *budget)
    masks, parents, paths = {}, defaultdict(list), []
    for order in orders.values():
        path = []
        for mask in _prefixes(order):
            key = mask.tobytes()
            masks.setdefault(key, mask)
            if path and key != path[-1] and path[-1] not in parents[key]:
                parents[key].append(path[-1])
            path.append(key)
        paths.append(path)
    keys = sorted(masks, key=lambda k: int(masks[k].sum()))
    # With a vacuous conformal budget the feasible set depends only on the
    # graph and the fixed labels. The same graph can occur in several tiers.
    cache = {} if unrestricted_cache is None else unrestricted_cache
    if "states" not in cache:
        cache["states"] = _enumerate(g, z, np.flatnonzero(z), np.flatnonzero(1-z),
                                     a, b, exact, a+b if total is None else total,
                                     min(80000, 6000000 // g.n))
    states = cache["states"]
    solved = {}
    for key in keys:
        mask = masks[key]
        fixed = g.y_true[mask]
        prior = [solved[x] for x in parents[key]]
        if any(r.infeasible for r in prior):
            solved[key] = FixedBounds()
            continue
        if states is not None:
            if key not in cache:
                cache[key] = _from_states(states, mask, fixed)
            solved[key] = replace(cache[key])
            continue
        # If both proven optima remain feasible, no new optimizations are necessary.
        inherited = next((r for r in prior if r.W_dual == r.W_primal and
                          np.array_equal(r.witness_min[mask], fixed) and
                          np.array_equal(r.witness_max[mask], fixed)), None)
        if inherited is not None:
            solved[key] = _exact(*inherited.bounds[1:3], inherited.witness_min, inherited.witness_max)
            continue
        args = (g, z, a, b, mask, fixed, exact, total)
        if key not in cache:
            cache[key] = solve_bounds_fixed(*args, time_limit=tl)
        r = solved[key] = replace(cache[key])
        if r.infeasible or not prior:
            continue
        r.dual_bump = max(0., r.W_dual - min(v.W_dual for v in prior))
        r.primal_bump = max(0., r.W_primal - min(v.W_primal for v in prior))
        if r.dual_bump > EPS and not r.retries:
            # Preserve both certificates on retry. If still time-limited, intersect
            # proven bounds by inclusion rather than replacing a width by a target.
            retry = solve_bounds_fixed(*args, time_limit=2*tl)
            assert not retry.infeasible
            r.retries += 1
            _inherit_inner(r, retry)
            _inherit_outer(r, retry)
            cache[key] = replace(r)
        for parent in prior:
            _inherit_outer(r, parent)
            if np.array_equal(parent.witness_min[mask], fixed) and parent.L_primal < r.L_primal:
                r.L_primal, r.witness_min, r.reused_witness = parent.L_primal, parent.witness_min, True
            if np.array_equal(parent.witness_max[mask], fixed) and parent.U_primal > r.U_primal:
                r.U_primal, r.witness_max, r.reused_witness = parent.U_primal, parent.witness_max, True
    for key in reversed(keys):
        r = solved[key]
        if not r.infeasible:
            for pk in parents[key]:
                _inherit_inner(solved[pk], r)
            r.status = classify(*r.bounds)
        _verify(r, g, z, budget, masks[key], covered)
    for key in keys:
        r = solved[key]
        if not r.infeasible:
            for pk in parents[key]:
                assert r.W_dual <= solved[pk].W_dual + EPS
                assert r.W_primal <= solved[pk].W_primal + EPS
    return [[solved[key] for key in path] for path in paths]


ENDPOINTS = ("L_dual", "L_primal", "U_primal", "U_dual")
FIELD_STATS = (*ENDPOINTS, "n_field_mismatch", "n_timeout", "n_retries",
               "n_inherited_dual", "n_reused_witness", "max_raw_dual_bump", "max_raw_primal_bump",
               "n_field_cert", "n_field_nonexact", "n_revealed")


def _field_job(job, cache=None):
    g, regime, pred, mode, tl = job
    orders = _orders(g, pred, regime)
    budget = _budget(g, pred, mode)
    fp, fn = _counts(pred.z, g.y_true)
    paths = _paths(g, pred.z, budget, orders, tl, cache)
    info = dict(study=g.study, regime=regime, budget_mode=mode, field=g.field,
                patient=g.patient, core=g.core, site=g.site, n=g.n, fold=pred.fold,
                n_train=pred.n_train, n_cal=pred.n_cal, quantile_rank=pred.rank, tau=pred.tau,
                q_total=float(pred.q_total), q_worst=float(pred.q_worst),
                full_budget_small_cal=mode != EXACT and pred.rank > pred.n_cal,
                fp=fp, fn=fn, D_true=_D(g, g.y_true), covered=_allowed(fp, fn, *budget))
    arr = np.array([[(*r.bounds, r.infeasible, 1 in (r.milp_status_min, r.milp_status_max),
                      r.retries, r.inherited_dual, r.reused_witness, r.dual_bump, r.primal_bump,
                      r.status in (MIX, SEG), r.W_dual > r.W_primal + 1e-11, nr)
                     for r, nr in zip(path, _sizes(g.n))] for path in paths], float)
    return info, arr


def _jobs(graphs, tl):
    return [(g, regime, pred, mode, tl) for g, regime, pred in prepare(graphs)
            for mode in _modes(g.study, regime)]


def _batch_job(jobs):
    cache = {}
    return [_field_job(job, cache) for job in jobs]


def _batches(graphs, tl):
    batches = defaultdict(list)
    for job in _jobs(graphs, tl):
        g, regime, pred, mode, _ = job
        a, b, exact, total = _budget(g, pred, mode)
        k = int(pred.z.sum())
        unrestricted = not exact and (total is None or total >= g.n) and a >= k and b >= g.n-k
        key = (g.study, g.field, None if unrestricted else (regime, mode))
        batches[key].append(job)
    return list(batches.values())


def _active_rows(graphs, workers, tl):
    out = _run(_batch_job, _batches(graphs, tl), workers)
    return patient_rows(list(itertools.chain.from_iterable(out)))


def _run(worker, jobs, workers):
    if workers == 1:
        return list(map(worker, jobs))
    start = time.perf_counter()
    out = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(worker, jobs), 1):
            out.append(result)
            if i % (10 if len(jobs) < 100 else 100) == 0 or i == len(jobs):
                print(f"{worker.__name__} {i}/{len(jobs)} ({time.perf_counter()-start:.1f}s)", flush=True)
    return out


def patient_rows(outputs):
    """Cartesian-product sums. NaN propagates if a single field is infeasible."""
    info, arrays = zip(*outputs)
    meta = pd.DataFrame(info)
    records = []
    for (study, regime, mode), group in meta.groupby(["study", "regime", "budget_mode"], sort=False):
        group = group.copy()
        group["weight"] = patient_weights(group)
        policy = [(s, 0) for s in STRATEGIES[:-1]] + [
            ("random", j) for j in range(_n_random(study, regime))]
        for pt, fields in group.groupby("patient", sort=False):
            weights = fields.weight.to_numpy()
            assert abs(weights.sum() - 1.) < 1e-12 and fields.fold.nunique() == 1
            x = np.stack([arrays[i] for i in fields.index])
            assert x.shape[1:] == (len(policy), len(FRACTIONS), len(FIELD_STATS))
            combined = x.sum(axis=0)
            combined[:, :, :4] = np.einsum("i,ijkl->jkl", weights, x[:, :, :, :4])
            combined[:, :, 9:11] = x[:, :, :, 9:11].max(axis=0)
            d = float(weights @ fields.D_true.to_numpy())
            n = int(fields.n.sum())
            fp, fn = int(fields.fp.sum()), int(fields.fn.sum())
            common = dict(study=study, patient=pt, regime=regime, budget_mode=mode,
                          unit=CORE_UNIT if study == NICHE else "patient",
                          graph="0-20um" if study == NICHE else "8-20um",
                          n_fields=len(fields), n_cores=fields.core.nunique(), n_cells=n,
                          site=fields.site.iloc[0] if fields.site.nunique() == 1 else "multiple",
                          fp=fp, fn=fn, accuracy=1.-(fp+fn)/n, D_true=d,
                          covered=bool(fields.covered.all()))
            for col in ("fold", "n_train", "n_cal", "quantile_rank", "tau", "q_total", "q_worst",
                        "full_budget_small_cal"):
                assert fields[col].nunique() == 1
                common[col] = fields[col].iloc[0]
            for (strategy, rnd), curve in zip(policy, combined):
                for f, row in zip(FRACTIONS, curve):
                    ld, lp, up, ud, mismatches = row[:5]
                    if mismatches:
                        assert np.isnan(row[:4]).all() and not common["covered"]
                        status = MISMATCH
                    else:
                        assert ld <= lp + 1e-11 and lp <= up + 1e-11 and up <= ud + 1e-11
                        status = classify(ld, lp, up, ud)
                    interval_hit = bool(ld - 1e-8 <= d <= ud + 1e-8)
                    false = (status == MIX and d <= TOL) or (status == SEG and d >= -TOL)
                    if common["covered"]:
                        assert interval_hit and not false
                    records.append(dict(**common, strategy=strategy, random_seed_index=rnd,
                                        reveal_frac=f, status=status, certified=status in (MIX, SEG),
                                        false_cert=false, interval_hit=interval_hit,
                                        **dict(zip(FIELD_STATS, row))))
    out = pd.DataFrame.from_records(records)
    for kind in ("dual", "primal"):
        w = f"W_{kind}"
        out[w] = out[f"U_{kind}"] - out[f"L_{kind}"]
        curves = out[w].to_numpy().reshape(-1, len(FRACTIONS))
        assert not np.any(np.diff(curves, axis=1) > EPS)
        assert not np.any(np.diff(np.isnan(curves).astype(int), axis=1) < 0)
        out[f"contraction_{kind}"] = (curves[:, :1] - curves).ravel()
    return out


def _flip_tail_bounds(d):
    """Enclose the full two-sided sign-flip probability using integer subset counts.

    A tail consists of subsets with 2*sum(abs(d)[subset]) <= sum(abs(d))-observed.
    Bound the rounding residual for *every* subset before counting on a coarse grid.
    Refine until both counts imply the same reported p. No random signs are sampled.
    """
    observed = abs(float(d.sum())) - 1e-11
    if observed <= 0:
        return 1., 1.
    ratios = [float(x).as_integer_ratio() for x in np.abs(d)]
    num, den = observed.as_integer_ratio()
    unit = max(den, *(b for _, b in ratios))  # All denominators are powers of two.
    weights = [a*(unit//b) for a, b in ratios]
    cutoff = (sum(weights) - num*(unit//den)) // 2
    weights = [w for w in weights if w <= cutoff]
    denom = 1 << (len(d)-1)  # Both tails, including ties.
    if not weights:
        return 1/denom, 1/denom
    divisor = math.gcd(*weights)
    weights = [w//divisor for w in weights]
    cutoff //= divisor
    assert len(weights) < 128  # The largest pooled cohort has 112 patients.
    # Try the common decimal lattice first for repeated, finite-precision widths.
    steps = [(cutoff >> power) + 1 for power in (14, 18, 20, 22)]
    decimal = unit // (10000 * divisor)
    if steps[1] <= decimal <= max(1, cutoff//128):
        steps.insert(0, decimal)
    for step in steps:
        bins = [(w + step//2)//step for w in weights]
        residuals = [w - step*k for w, k in zip(weights, bins)]
        low = (cutoff - sum(max(0, e) for e in residuals)) // step
        high = (cutoff - sum(min(0, e) for e in residuals)) // step
        # Cumulative counts in two 64-bit limbs. The initial empty set fits every budget.
        a = np.ones(high+1, np.uint64)
        b = np.zeros_like(a)
        for i, k in enumerate(bins):
            if k > high:
                continue
            src = slice(0, high+1-k)
            if i >= 63:
                b[k:] += b[src] + (a[k:] > ~a[src])
            a[k:] += a[src]
        lo = ((int(b[low]) << 64) + int(a[low])) / denom
        hi = min(1., ((int(b[high]) << 64) + int(a[high])) / denom)
        assert 0 < lo <= hi <= 1
        digits = max(4, 2 - math.floor(math.log10(lo)))
        if round(lo, digits) == round(hi, digits):
            break
    return lo, hi


def _report_prob(lo, hi):
    """Round where both bounds match; otherwise return conservative certified upper bound hi."""
    if lo == hi or not np.isfinite(lo):
        return lo
    for digits in range(40, -1, -1):
        p = round(float(lo), digits)
        if p > 0 and p == round(float(hi), digits):
            return p
    return float(hi)


def _paired_flip(values, tag, binary):
    """Use the shared flip convention and tolerance, extending exact counts beyond n=17."""
    a = values[np.isfinite(values)]
    d = a[np.abs(a) > 1e-13]
    if len(d) <= 17:
        p = flip(a, tag)
        return p, p, "exact" if len(a) >= 2 else "insufficient"
    if binary:
        # Seed averages are multiples of 1/10. Count sign patterns with integer sums.
        steps = np.rint(np.abs(d)*10).astype(int)
        assert np.allclose(steps, np.abs(d)*10, atol=1e-10, rtol=0)
        ways = [1]
        for step in steps.tolist():
            nxt = [0] * (len(ways) + 2*step)
            for i, count in enumerate(ways):
                nxt[i] += count
                nxt[i + 2*step] += count
            ways = nxt
        center, target = len(ways)//2, int(round(abs(float(d.sum()))*10))
        hits = sum(count for i, count in enumerate(ways) if abs(i-center) >= target)
        p = hits / (1 << len(d))
        return p, p, "exact_integer"
    if len(d) <= 34:
        # Meet in the middle, including all 20-core comparisons.
        obs = abs(float(d.sum())) - 1e-11
        if obs <= 0:
            return 1., 1., "exact"
        def sums(x):
            s = np.array([0.])
            for v in x:
                s = np.concatenate((s-v, s+v))
            return s
        mid = len(d)//2
        left, right = sums(d[:mid]), np.sort(sums(d[mid:]))
        hits = np.searchsorted(right, -obs-left, side="right").sum()
        hits += (len(right)-np.searchsorted(right, obs-left)).sum()
        p = float(hits) / (1 << len(d))
        return p, p, "exact_mitm"
    lo, hi = _flip_tail_bounds(d)
    return lo, hi, "exact_integer" if lo == hi else "certified_rounding"


def _contrast(deltas, metric, tag, test):
    d = np.asarray(deltas, float)
    d = d[np.isfinite(d)]
    d[np.abs(d) <= 1e-13] = 0.
    if test:
        mean, low, high = ci(d, tag)
        p_lo, p_hi, method = _paired_flip(d, tag, metric == "cert_rate")
        p_sign = sign_test(d)["p_sign"] if len(d) else np.nan
    else:
        # All policies share the empty mask. Remove round-off from averaging the seeds.
        assert np.all(np.abs(d) < 1e-12)
        mean = low = high = 0. if len(d) else np.nan
        p_lo = p_hi = p_sign = np.nan
        method = "common_empty_mask"
    return {f"delta_{metric}": mean, f"ci_lo_{metric}": low, f"ci_hi_{metric}": high,
            f"n_pairs_{metric}": len(d), f"p_flip_{metric}": _report_prob(p_lo, p_hi),
            f"p_flip_lb_{metric}": p_lo, f"p_flip_ub_{metric}": p_hi, f"flip_method_{metric}": method,
            f"p_sign_{metric}": p_sign}


def summarize_active_audit(pt_df):
    """Average policy replicates within a patient/core, then pair and bootstrap units."""
    data = pt_df.copy()
    keys = ["study", "regime", "budget_mode", "reveal_frac"]
    unit_keys = keys + ["strategy", "patient"]
    assert not data.duplicated(unit_keys + ["random_seed_index"]).any()
    assert data.status.isin(STATES).all()
    counts = []
    for state in STATES:
        col = "n_infeasible_mismatch" if state == MISMATCH else "n_" + state
        data[col] = data.status.eq(state)
        counts.append(col)
    data["cert_rate"] = data.certified.astype(float)
    metrics = ("cert_rate", "W_dual", "W_primal", "contraction_dual", "contraction_primal")
    data["observed_reveal_frac"] = data.n_revealed / data.n_cells
    data["field_cert_rate"] = data.n_field_cert / data.n_fields
    measures = ["accuracy", "covered", "false_cert", "interval_hit", "n_cells", "n_fields",
                "n_field_mismatch", "fp", "fn", "field_cert_rate", "n_timeout", "n_field_nonexact",
                "observed_reveal_frac", "full_budget_small_cal", *metrics, *counts]
    group = data.groupby(unit_keys, sort=False)
    units = group[measures].mean()
    units["n_seeds"] = group.size()
    units["n_feasible_seeds"] = group.W_dual.count()
    units["max_raw_dual_bump"] = group.max_raw_dual_bump.max()
    units["max_raw_primal_bump"] = group.max_raw_primal_bump.max()
    # Work counts are totals over all runs, unlike the seed-averaged outcome indicators.
    units["total_retries"] = group.n_retries.sum()
    units["total_inherited_dual"] = group.n_inherited_dual.sum()
    units = units.reset_index()
    units["source"] = units.study
    common = units.study.isin(STUDIES) & units.regime.isin(("vm_CD3", "sim_95_iid", "sim_95_spatial_corr"))
    pooled = units.loc[common].copy()
    complete = pooled.groupby(keys[1:]).study.transform("nunique").eq(len(STUDIES))
    units = pd.concat([units, pooled.loc[complete].assign(study="Pooled")], ignore_index=True)

    rows = []
    for key, frame in units.groupby(keys, sort=True):
        study, regime, mode, f = key
        base = dict(section="active_audit", study=study, regime=regime, budget_mode=mode,
                    graph="0-20um" if study == NICHE else "8-20um",
                    unit=CORE_UNIT if study == NICHE else "patient", reveal_frac=f)
        # Patient identifiers need only be unique within the source cohort.
        paired = frame.set_index(["strategy", "source", "patient"], verify_integrity=True).sort_index()
        reference = paired.loc["graph_risk"]
        base["n_units"] = len(reference)
        base["n_cores" if study == NICHE else "n_patients"] = len(reference)
        base["n_fields"] = int(reference.n_fields.sum())
        contrasts = []
        for strategy in STRATEGIES:
            t = paired.loc[strategy]
            assert t.index.equals(reference.index) and t.n_seeds.nunique() == 1
            ncert, false = t.cert_rate.sum(), t.false_cert.sum()
            row = dict(**base, strategy=strategy, n_seeds=int(t.n_seeds.iloc[0]),
                       accuracy_mean=t.accuracy.mean(), coverage_rate=t.covered.mean(),
                       accuracy_cell=1-(t.fp.sum()+t.fn.sum())/t.n_cells.sum(),
                       n_cells=int(t.n_cells.sum()), n_vacuous_small_cal=t.full_budget_small_cal.sum(),
                       observed_reveal_frac=t.observed_reveal_frac.mean(),
                       n_field_mismatch=t.n_field_mismatch.sum(),
                       field_mismatch_rate=t.n_field_mismatch.sum()/t.n_fields.sum(),
                       mean_field_cert_rate=t.field_cert_rate.mean(),
                       n_field_timeout=t.n_timeout.sum(), n_field_nonexact=t.n_field_nonexact.sum(),
                       max_raw_primal_bump=t.max_raw_primal_bump.max(),
                       interval_hit_rate=t.interval_hit.mean(), n_certified=ncert,
                       false_cert_count=false, false_cert_rate_all=false/len(t),
                       false_cert_rate_cond=false/ncert if ncert else np.nan,
                       mean_contraction_dual=t.contraction_dual.mean(),
                       mean_contraction_primal=t.contraction_primal.mean(),
                       n_units_with_width=t.W_dual.count(), n_feasible_unit_seeds=t.n_feasible_seeds.sum(),
                       max_raw_dual_bump=t.max_raw_dual_bump.max(),
                       total_retries=int(t.total_retries.sum()),
                       total_inherited_dual=int(t.total_inherited_dual.sum()),
                       **{name: t[name].sum() for name in counts})
            assert abs(sum(row[name] for name in counts) - len(t)) < 1e-8
            for metric in metrics[:3]:
                name = metric if metric == "cert_rate" else "mean_" + metric
                row[name], row[metric+"_lo"], row[metric+"_hi"] = ci(t[metric], ("m6", key, strategy, metric))
            if study == NICHE:
                row.update(cert_rate_core=row["cert_rate"], coverage_rate_core=row["coverage_rate"],
                           core_mismatch_rate=t.n_infeasible_mismatch.mean())
            else:
                row.update(cert_rate_pt=row["cert_rate"], coverage_rate_pt=row["coverage_rate"],
                           patient_mismatch_rate=t.n_infeasible_mismatch.mean())
            rows.append(row)
            if strategy == "graph_risk":
                continue
            diff = dict(**base, strategy="graph_risk_minus_" + strategy)
            for metric in metrics:
                tag = ("m6_paired", key, strategy, metric)
                diff.update(_contrast(reference[metric] - t[metric], metric, tag, f > 0))
            contrasts.append(diff)
        # Each endpoint has its own family of three paired baseline comparisons.
        for metric in metrics:
            # Holm is coordinatewise monotone. Adjust both endpoints before rounding.
            lo = holm([row["p_flip_lb_" + metric] for row in contrasts])
            hi = holm([row["p_flip_ub_" + metric] for row in contrasts])
            for row, a, b in zip(contrasts, lo, hi):
                row["p_holm_" + metric] = _report_prob(a, b)
        for row in contrasts:
            for name in ("p_flip", "p_sign", "p_holm"):
                row[name] = row[name + "_cert_rate"]
        rows.extend(contrasts)
    return pd.DataFrame(rows)


def run_part_a(tl, workers):
    name, pt_name = "m6_active_audit.csv", "m6_active_audit_patients.csv.gz"
    graphs = ident.load_fields()
    sizes = {study: (len({g.patient for g in graphs if g.study == study}),
                     sum(g.study == study for g in graphs)) for study in STUDIES}
    assert sizes == {"Orion": (21, 124), "Haist": (66, 452), "Schurch": (25, 110)}
    patients = _active_rows(graphs, workers, tl)
    _save(patients, pt_name)
    summary = summarize_active_audit(patients)
    _save(summary, name)
    print(f"Part A: {len(patients)} patient/run rows, {len(summary)} summaries", flush=True)


def _radius_job(job):
    g, graph = job
    y = g.y_true
    stats = ident.mixing_stats(g, y)
    h, hm, d = stats["H"], stats["H_mix"], stats["D"]
    geary = h / hm
    assert abs(d - hm*(geary-1)) < 1e-12
    # Newman uses class proportions at edge ends, not unweighted vertex prevalence.
    q = int(g.degree @ y) / (2*g.m)
    r = 1. - h/(2*q*(1.-q)) if 0 < q < 1 else np.nan
    row = dict(study=NICHE, unit=CORE_UNIT, site=g.site, core=g.core, field=g.field, graph=graph,
               n=g.n, m=g.m, n_T=int(y.sum()), n_Ep=g.n-int(y.sum()), H_true=h, H_mix=hm,
               D_true=d, geary_C=geary, newman_r=r, is_segregated=d < 0)
    for target, mode, delta in (("r_zero", "zero", 0.), ("r_band05", "band", .05)):
        result = ident.solve_radius(g, y, target_mode=mode, delta=delta,
                                    max_bnb_depth=5, milp_time_limit=6.0)
        if result.radius is not None:
            assert 0 <= result.radius_lb <= result.radius <= g.n
            assert np.count_nonzero(result.witness_y != y) == result.radius
            assert np.sign(d) * _D(g, result.witness_y) <= delta + 1e-9
        if result.certified_exact:
            assert result.radius_lb == (result.radius if result.radius is not None else g.n+1)
        row[target+"_lb"] = result.radius_lb
        row[target] = result.radius if result.radius is not None else -1
        row[target+"_exact"] = result.certified_exact
        row[target+"_method"] = result.method
        name = "radius" if mode == "zero" else "band_radius"
        row[name+"_lb"], row[name] = result.radius_lb, result.radius
    return row


def _phase_counts(frame, target, percent):
    # The integer product avoids rounding e.g. floor(20 * 0.05) down to zero.
    budget = frame.n.to_numpy(int) * (100 - percent) // 100
    take = budget >= 1
    eligible = frame.loc[take]
    b = budget[take]
    unreachable = eligible[target + "_method"].eq("unreachable").to_numpy()
    r_lb = eligible[target + "_lb"].to_numpy()
    r = eligible[target].to_numpy()
    undec_no_wit = eligible[target + "_method"].eq("undecided").to_numpy() & (r < 0)
    lower = unreachable | (b < r_lb)
    upper = unreachable | undec_no_wit | ((r >= 0) & (b < r))
    assert np.all(lower <= upper)
    undecided = upper & ~lower
    assert not (undecided & eligible[target + "_exact"].to_numpy(bool)).any()
    graph = frame.graph.iloc[0]
    points = pd.DataFrame({"core": eligible.core.to_numpy(), "lb": lower, "ub": upper})
    grouped = points.groupby("core")
    rates = grouped[["lb", "ub"]].mean()
    sizes = grouped.size().to_numpy()
    row = dict(section="phase_transition", study=NICHE, graph=graph, site="overall",
               unit=CORE_UNIT, target=target, accuracy=percent/100, accuracy_pct=percent,
               n_cores=frame.core.nunique(),
               n_fields=len(frame), n_B_zero=int((~take).sum()), n_eligible_fields=len(b),
               n_eligible_cores=len(rates), n_certified=int(lower.sum()),
               n_refuted=int((~upper).sum()), n_undecided=int(undecided.sum()))
    # Resample cores together with all their eligible fields for both estimands.
    if len(rates) >= 2:
        rng = np.random.default_rng(seed(("phase", graph, percent)))
        idx = rng.integers(len(rates), size=(20000, len(rates)))
        den = sizes[idx].sum(axis=1)
    for bound in ("lb", "ub"):
        name = "cert_" + bound
        vals = rates[bound].to_numpy()
        row[name] = vals.mean() if len(vals) else np.nan
        row["field_" + name] = points[bound].mean()
        core_ci = field_ci = (np.nan, np.nan)
        if len(vals) >= 2:
            core_ci = np.quantile(vals[idx].mean(axis=1), [.025, .975])
            field_ci = np.quantile((vals*sizes)[idx].sum(axis=1)/den, [.025, .975])
        row[name+"_lo"], row[name+"_hi"] = core_ci
        row["field_"+name+"_lo"], row["field_"+name+"_hi"] = field_ci
    return row


def _biology(frame, site):
    """Each core contributes one mean or one median, regardless of its field count."""
    graph = frame.graph.iloc[0]
    row = dict(section="biology", study=NICHE, graph=graph, site=site, unit=CORE_UNIT,
               n_cores=frame.core.nunique(), n_fields=len(frame),
               n_undefined_newman=int(frame.newman_r.isna().sum()),
               n_exact_zero=int(frame.r_zero_exact.sum()), n_exact_band05=int(frame.r_band05_exact.sum()))
    radii = ["r_zero_lb", "r_zero", "r_band05_lb", "r_band05"]
    measurements = frame[["D_true", "geary_C", "newman_r", "is_segregated", *radii]].copy()
    measurements.rename(columns={"is_segregated": "frac_segregated"}, inplace=True)
    # A missing witness (-1) is not a measured radius. Keep its proved lower bound.
    measurements[radii] = measurements[radii].where(measurements[radii] >= 0)
    cores = measurements.groupby(frame.core)
    means, medians = cores.mean(), cores[radii].median()
    for col in means:
        name = "mean_" + col if col in radii else col
        row["n_cores_" + col] = means[col].count()
        row[name], row[name+"_lo"], row[name+"_hi"] = ci(means[col], ("biology", graph, site, name))
    for col in radii:
        name = "median_" + col
        vals = medians[col].dropna().to_numpy()
        row[name] = np.median(vals) if len(vals) else np.nan
        bounds = (np.nan, np.nan)
        if len(vals) >= 2:
            rng = np.random.default_rng(seed(("biology", graph, site, name)))
            samples = rng.choice(vals, (20000, len(vals)))
            bounds = np.quantile(np.median(samples, axis=1), [.025, .975])
        row[name+"_lo"], row[name+"_hi"] = bounds
    return row


def _niche_summary(fields):
    rows = []
    for _, frame in fields.groupby("graph", sort=False):
        overall = _biology(frame, "overall")
        rows.append(overall)
        for site in ("LUAD", "LUSC"):
            rows.append(_biology(frame.loc[frame.site == site], site))
        for metric in ("D_true", "geary_C", "newman_r", "is_segregated"):
            rng = np.random.default_rng(seed(("niche_sites", frame.graph.iloc[0], metric)))
            vals = [frame.loc[frame.site == site].groupby("core")[metric].mean().dropna().to_numpy()
                    for site in ("LUAD", "LUSC")]
            x, y = vals
            if len(x) and len(y):
                delta = (rng.choice(x, (20000, len(x))).mean(axis=1) -
                         rng.choice(y, (20000, len(y))).mean(axis=1))
                name = "frac_segregated" if metric == "is_segregated" else metric
                name = "LUAD_minus_LUSC_" + name
                overall[name] = x.mean() - y.mean()
                overall[name+"_lo"], overall[name+"_hi"] = np.quantile(delta, [.025,.975])
        for target in ("r_zero", "r_band05"):
            rows.extend(_phase_counts(frame, target, percent) for percent in ACCURACIES)
    return pd.DataFrame(rows)


def run_part_b(tl, workers):
    primary, comparison = load_niche()
    jobs = [(g, graph) for cohort, graph in ((primary, "0-20um"), (comparison, "8-20um"))
            for g in cohort]
    fields = pd.DataFrame(_run(_radius_job, jobs, workers))
    assert fields.groupby("field").graph.nunique().eq(2).all()
    assert (fields.D_true - fields.H_mix*(fields.geary_C - 1)).abs().max() < 1e-12
    _save(fields, "m6_niche_fields.csv.gz")
    summary = _niche_summary(fields)
    core_rows = _active_rows(primary, workers, tl)
    _save(core_rows, "m6_niche_audit_cores.csv.gz")
    active = summarize_active_audit(core_rows)
    _save(pd.concat([summary, active], ignore_index=True), "m6_niche_epit_vs_t.csv")
    print(f"Part B: {len(primary)} paired fields, {len(active)} active summaries", flush=True)


def _timed_job(job):
    start = time.perf_counter()
    result = _radius_job(job) if len(job) == 2 else _field_job(job)
    return time.perf_counter() - start, result


def run_bench(tl, workers):
    """Time complete audit paths on 30 fields and both radii on 10 matched graph pairs."""
    start = time.perf_counter()
    graphs = ident.load_fields()
    primary, comparison = load_niche()
    sampled = {}
    for study, regime in (("Orion", "actual_T"), ("Haist", "vm_CD3"), (NICHE, None)):
        # One midpoint per cell-count decile, independent of outcomes.
        fields = sorted((g for g in graphs + primary if g.study == study), key=lambda g: (g.n, g.field))
        for i in range(10):
            g = fields[(2*i+1)*len(fields)//20]
            sampled[study, g.field] = regime or _regimes(NICHE)[i % 4]
    assert len(sampled) == 30
    # Use full-cohort splits. Count distinct masks in each cache without solving them.
    workload, sample_work = defaultdict(int), defaultdict(int)
    audits = []
    for batch in _batches(graphs + primary, tl):
        seen = set()
        for job in batch:
            g, regime, pred, mode, _ = job
            assert pred.rank <= pred.n_cal
            masks = {m.tobytes() for order in _orders(g, pred, regime).values() for m in _prefixes(order)}
            workload[g.study, mode] += len(masks - seen)
            seen.update(masks)
            if sampled.get((g.study, g.field)) == regime:
                audits.append(job)
                sample_work[g.study, mode] += len(masks)
    radii = [(g, graph) for cohort, graph in ((primary, "0-20um"), (comparison, "8-20um"))
             for g in cohort if (NICHE, g.field) in sampled]
    assert len(audits) == 70 and len(radii) == 20
    print(f"Benchmark: 10 Orion actual_T, 10 Haist vm_CD3, 10 Niche fields, "
          f"{len(audits)} audit jobs + {len(radii)} graph jobs, workers={workers}, "
          f"milp_tl={tl:g}s, radius_tl=6s", flush=True)
    audits.sort(key=lambda job: -job[0].n)
    timed = _run(_timed_job, audits + radii, workers)
    elapsed = defaultdict(float)
    outputs = []
    for seconds, (info, arr) in timed[:len(audits)]:
        elapsed[info["study"], info["budget_mode"]] += seconds
        outputs.append((info, arr))
    patients = patient_rows(outputs)
    assert not patients.full_budget_small_cal.any()
    summary = summarize_active_audit(patients)
    radius_time, fields = zip(*timed[len(audits):])
    niche = _niche_summary(pd.DataFrame(fields))
    assert len(summary) and len(niche) == 42
    for study in ("Orion", "Haist", NICHE):
        seconds = sum(v for (s, _), v in elapsed.items() if s == study)
        print(f"{study}: 10 fields, audit {seconds:.3f} worker-s", flush=True)
    print(f"Niche radii: 10 pairs, {sum(radius_time):.3f} worker-s", flush=True)
    # Extrapolate by prefix counts, accounting for the different random seed counts.
    projected = defaultdict(float)
    for (study, mode), count in workload.items():
        source = "Orion" if study == "Schurch" else study
        key = (source, TOTAL if source == "Haist" and mode == WORST else mode)
        projected[study] += count * elapsed[key] / sample_work[key] / workers
    part_a = sum(projected[s] for s in STUDIES)
    part_b = projected[NICHE] + len(primary) * sum(radius_time) / 10 / workers
    print("Projected solver wall time by mask count (Schurch uses Orion, Haist worst uses total, "
          "excludes setup, summaries and I/O):")
    for label, seconds in (("a", part_a), ("b", part_b)):
        print(f"--part {label}: {seconds:.3f} s ({seconds/3600:.4f} h)")
    print(f"PASS benchmark ({time.perf_counter()-start:.3f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--milp-tl", type=float, default=1.5)
    parser.add_argument("--part", choices=["all", "check", "a", "b"], default="all")
    parser.add_argument("--bench", action="store_true", help="Time 30 fields without writing results")
    args = parser.parse_args()
    if args.workers < 1 or not np.isfinite(args.milp_tl) or args.milp_tl <= 0:
        parser.error("workers and milp-tl must be positive")
    if args.bench:
        run_bench(args.milp_tl, args.workers)
        return
    if args.part in ("check", "all"):
        run_checks(args.milp_tl)
    if args.part in ("a", "all"):
        run_part_a(args.milp_tl, args.workers)
    if args.part in ("b", "all"):
        run_part_b(args.milp_tl, args.workers)


if __name__ == "__main__":
    main()


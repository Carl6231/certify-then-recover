"""M9. Design-based, fixed-population confidence intervals for a weighted sum.

Run with python -m certify_then_recover.evalue_sharpening. Import
exact_eb_evalue_ci and verify_eb_supermartingale without loading the study.
The draws are independent Poisson inclusions conditional on fixed tissues and
predictors. Dependence between the fixed spatial errors is unrestricted.

Proof. Condition on the permutation and previous units, freeze all controls in
the current unit, and omit certainty fields. Write q=1-p, s=lambda*a*(Y-b)/p.
Then lambda*Z=(I-p)*s. For a single common signed lambda in each component:

* CGF. g(s)=p exp(qs)+q exp(-ps) is convex. Subtract log max(g(l),g(u))
  for the two predictable endpoints of s. The conditional mean of the
  exponential is at most one, for any finite lambda.
* EB. With an observed-only penalty I*k*s^2, the two-point expectation is
      h(s,k)=q exp(-ps)+p exp(qs-k*s^2).
  A finite k is impossible if q exp(-ps)>=1. For any desired common slope,
  replace b by the closest predictable b' with min s >= rho*log(q)/p.
  Equivalently add delta=max(0,rho*log(q)/p-min s) to s and subtract p*delta
  from lambda*a*b. This changes the betting control, never the estimand.
  Such a shift is necessary beyond the old cap if no penalty is paid on I=0.
  Define R(s)=qs-log((1-q exp(-ps))/p). R(0)=R'(0)=0,
  R''(s)=p^2 q exp(-ps)/(1-q exp(-ps))^2 > 0, R'''(s)<0. Thus
      K(s)=R(s)/s^2=int_0^1 (1-u) R''(u*s) du
  is decreasing, with K(0)=q/2. For each predictable lower endpoint l,
  k=K(l) is sufficient and sharp on the interval (by continuity at zero).
  I*k*s^2 = lambda^2*k/q * Vhat, Vhat=I*q*(a/p)^2*(Y-b')^2.
  Hence h<=1. I*R(s) gives equality pointwise (E_eb_opt). R(s) is the
  exact pointwise observed-residual penalty for this two-point factor.
  The name implies no global optimality over e-values, controls or grids.
  This is the original exponential factor with a slope-specific safe center.
* All factors are nonnegative. Conditional independence within each unit,
  then iterated expectation across units, give E[product]<=1. Factorization
  at the truth leaves exactly -lambda*theta in each log product. Varying
  lambda by field or unit would leave unobservable weighted partial truths.
  No estimated previous unit total substitutes for its true value here.
  A fixed convex mixture preserves the inequality. Markov at 2/alpha on
  each monotone tail and a union bound give coverage >=1-alpha. The observed
  support intersection is separately identified in the output.

E_m7 is the unchanged M7 benchmark. E_m7_tight changes only its enclosure.
E_grid mixes safe geometric M7 bets on the tighter enclosure. These three
use M7's equal mixture of zero and predictable controls for GPPI. E_cgf,
E_eb_ht and E_eb_opt use the predictable control directly for GPPI, and
zero for HT (before any stated safety shift). Grids and priors below use
geometry and the sampling design only. No selection by observed width or power.
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

RHO = .90
PRIOR = np.array([1., 3., 6., 8., 6., 3., 1.])/28
SCALES = np.geomspace(.5, 2., len(PRIOR))
GRID = .99 * .70**np.arange(4, -1, -1)
GRID_PRIOR = np.array([1., 2., 4., 8., 16.])/31
EB = "E_eb_ht"
OPT = "E_eb_opt"
CGF = "E_cgf"
METHODS = ("E_m7", "E_m7_tight", "E_grid", CGF, EB, OPT, "Wald")
NA = np.nan


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _penalty(s, p):
    """Exact pointwise observed-residual penalty on s > log(1-p)/p."""
    q = 1.-p
    return q*s - np.log1p(-(q/p)*np.expm1(-p*s))


def _quadratic(l, p):
    # Stable even in the removable singularity. R''(min(l,0))/2 bounds
    # K(l) in a tiny neighborhood of zero, avoiding cancellation in R.
    small = np.abs(l) < 1.e-5
    k = _penalty(l, p)/np.where(small, 1., l*l)
    if small.any():
        r, z = p[small], np.minimum(l[small], 0.)
        expm = np.expm1(-r*z)
        k[small] = .5*(1-r)*(1+expm)/(1-(1-r)/r*expm)**2
    return k


def _design(a, p, bounds, alpha=.05):
    """Common slopes. Reference CGF variance and rms inverse safe limit."""
    L, U = bounds.T
    v = a*a*(1-p)/p
    ref = v @ np.maximum(L*L, U*U)
    cgf = math.sqrt(2*math.log(2/alpha)/ref) if ref > 0 else 1.
    cap = -np.log1p(-p)
    eb = []
    for span in (np.maximum(-L, 0.), np.maximum(U, 0.)):
        inv2 = v @ ((a*span/cap)**2)
        eb.append(math.sqrt(v.sum()/inv2) if inv2 > 0 else cgf)
    return cgf*SCALES**2, np.array(eb)[:, None]*SCALES


def _cgf(s, p):
    # log g = log(1+p*expm1(s))-p*s. Fall back for extreme arguments.
    if s.max() > 600. or s.min() < -16.:
        return np.logaddexp(np.log(p)+(1-p)*s, np.log1p(-p)-p*s)
    return np.log1p(p*np.expm1(s))-p*s


def _new_terms(y, a, p, bounds, keep, b, methods, alpha=.05):
    """Only observed entries of y are accessed. b may have one shared row."""
    active = p < 1
    fixed = a[~active] @ y[~active]
    a, p, bounds = a[active], p[active], bounds[active]
    b = b[:, active]
    nr = len(keep)
    out = {name: [] for name in methods}
    if not len(p):
        for name in out:
            out[name] = [(np.array([t]), np.full((1, nr), t*fixed), np.ones(1))
                         for t in (1., -1.)]
        return out
    draw, field = np.nonzero(keep[:, active])
    base = fixed + b @ a
    L, U = bounds.T
    r = a/p
    prob = p[field]
    obs_b = b[0, field] if len(b) == 1 else b[draw, field]
    resid = r[field]*(y[active][field]-obs_b)
    cgrid, egrid = _design(a, p, bounds, alpha)
    floor = RHO*np.log1p(-p)/p

    def total(values):
        return np.bincount(draw, weights=values, minlength=nr)

    if CGF in out:
        estimate = base + total(resid)
    for j, sign in enumerate((1, -1)):
        if CGF in out:
            slopes = sign*cgrid
            logs = slopes[:, None]*estimate
            left, right = r*(L-b), r*(U-b)
            for line, t in zip(logs, slopes):
                line -= np.maximum(_cgf(t*left, p), _cgf(t*right, p)).sum(1)
            out[CGF].append((slopes, logs, PRIOR))
        if EB not in out and OPT not in out:
            continue
        slopes = sign*egrid[j]
        edge = r*((L if sign > 0 else U)-b)
        quad = np.empty((len(slopes), nr))
        opt = np.empty_like(quad)
        for i, t in enumerate(slopes):
            lower = t*edge
            shift = np.maximum(floor-lower, 0.)
            baseline = t*base - shift @ p
            obs = (0 if len(b) == 1 else draw, field)
            s = t*resid + shift[obs]
            if EB in out:
                l = np.maximum(lower[obs], floor[field])
                k = _quadratic(l, prob)
                quad[i] = baseline + total(s-k*s*s)
            if OPT in out:
                opt[i] = baseline + total(s-_penalty(s, prob))
        if EB in out:
            out[EB].append((slopes, quad, PRIOR))
        if OPT in out:
            out[OPT].append((slopes, opt, PRIOR))
    return out


def _invert(terms, support, alpha=.05):
    """Bisect outwards on support. A fully rejected tail gives lo > hi."""
    endpoints = []
    for slopes, logs, prior in terms:
        _require(np.isfinite(logs).all() and np.isfinite(slopes).all(), "nonfinite bet")
        side = 1. if slopes[0] > 0 else -1.
        lo, hi = support if side > 0 else (-support[1], -support[0])
        t = np.abs(slopes)[:, None]
        z = logs + np.log(prior*alpha/2)[:, None]

        def reject(x):
            # An individual summand above exp(1) already implies rejection.
            return np.exp(np.minimum(z-t*x, 1.)).sum(0) > 1.

        root = np.full(logs.shape[1], lo, dtype=float)
        # After reflecting the negative tail, hi is always least favorable
        # for rejection. A rejected hi has no root on support, even at L=U.
        full = reject(hi)
        root[full] = np.nextafter(hi, np.inf)
        idx = reject(lo) & ~full
        if idx.any() and lo < hi:
            z = z[:, idx]
            left = root[idx]
            right = np.full_like(left, hi)
            for _ in range(50):
                mid = (left+right)*.5
                move = reject(mid)
                left = np.where(move, mid, left)
                right = np.where(move, right, mid)
            root[idx] = left
        endpoints.append(side*root)
    return tuple(endpoints)


def _support(y, a, p, bounds):
    use = p < 1
    return a[~use] @ y[~use] + a[use] @ bounds[use]


def _m7():
    from certify_then_recover import recover_gppi
    return recover_gppi


def exact_eb_evalue_ci(y, a, p, bounds, keep, x=None, starts=None, order=None, *,
                       method=EB, alpha=.05, intersect_observed=False):
    """Return (lower, upper) for one draw or arrays for a matrix of draws.

    Arguments in field order: y (NaN allowed when never sampled), weights a,
    probabilities p, (fields,2) label-free bounds, boolean keep. Omit x for HT.
    With a fixed pre-audit proxy x, pass M7 unit start indices and a permutation
    of unit indices per draw. A 1-D permutation is shared across draws. The
    only fitted quantity is M7's exclusive-prefix beta. method is 'E_eb_ht'
    (quadratic), 'E_eb_opt' (exact observed penalty), or 'E_cgf'. The design
    and the choice of method must be fixed before sampling. To reproduce
    the benchmark use [tight_graph_support(g, estimand) for g in fields].
    A lower endpoint above the upper endpoint encodes an empty confidence
    set. Both detection events must be false in that case.
    """
    y, a, p, bounds = [np.asarray(v, float) for v in (y, a, p, bounds)]
    keep = np.asarray(keep)
    single = keep.ndim == 1
    keep = np.atleast_2d(keep)
    _require(method in (EB, OPT, CGF) and 0 < alpha < 1, "invalid method or alpha")
    _require(y.ndim == 1 and len(y) > 0 and a.shape == p.shape == y.shape and
             bounds.shape == (len(y), 2) and keep.ndim == 2 and len(keep) > 0 and
             keep.shape[1] == len(y) and np.isin(keep, (0, 1)).all(), "invalid field arrays")
    keep = keep.astype(bool, copy=False)
    seen = keep.any(0)
    _require(np.isfinite(bounds).all() and (bounds[:, 0] <= bounds[:, 1]).all()
             and np.isfinite(a).all() and (a > 0).all() and ((p > 0) & (p <= 1)).all()
             and keep[:, p == 1].all() and np.isfinite(y[seen]).all()
             and (y[seen] >= bounds[seen, 0]-1.e-12).all()
             and (y[seen] <= bounds[seen, 1]+1.e-12).all(), "invalid design or observation")
    y = np.where(seen, y, 0.)
    if x is None:
        b = np.zeros((1, len(a)))
    else:
        x, starts, order = np.asarray(x, float), np.asarray(starts), np.asarray(order)
        _require(x.shape == y.shape and np.isfinite(x).all() and starts.ndim == 1
                 and starts.size and starts.dtype.kind in "iu" and starts[0] == 0
                 and starts[-1] < len(a) and (starts[1:] > starts[:-1]).all()
                 and order.dtype.kind in "iu" and order.ndim in (1, 2), "invalid unit design")
        order = np.broadcast_to(order, (len(keep), len(starts)))
        _require(np.all(np.sort(order, axis=1) == np.arange(len(starts))), "bad permutation")
        b = _m7().roi_beta(y, x, a, p, keep, starts, order)*x
    terms = _new_terms(y, a, p, bounds, keep, b, (method,), alpha)[method]
    lo, hi = _invert(terms, _support(y, a, p, bounds), alpha)
    if intersect_observed:
        observed = _observed_support(y, a, bounds, keep)
        lo, hi = np.maximum(lo, observed[:, 0]), np.minimum(hi, observed[:, 1])
    return (float(lo[0]), float(hi[0])) if single else (lo, hi)


def _observed_support(y, a, bounds, keep):
    return (keep @ (a*y))[:, None] + (~keep) @ (a[:, None]*bounds)


def _spin_upper(Q):
    """Certify max x'Qx, x in {-1,1}^n, Q integral with zero diagonal.

    A low-rank relaxation suggests a diagonal and a square factor B. Neither
    convergence nor an eigenvalue tolerance is needed for validity. For any
    integer B, x'Qx <= x'(Q+B'B/c^2)x <= trace + sum(abs(off-diagonal)).
    All products, partial sums and absolute row sums below are exact integers
    in binary64 (checked before multiplication), with a power-of-two scale.
    """
    n = len(Q)
    val, vec = np.linalg.eigh(Q)
    if val[-1] <= 0:
        return int(np.abs(Q).sum())
    F = vec[:, -min(12, n):].copy()
    step = 1./np.max(np.abs(val))
    for _ in range(48):
        F += step*(Q @ F)
        F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1.e-15)
    d = np.sum(F*(Q @ F), axis=1)
    eig, V = np.linalg.eigh(np.diag(d)-Q)
    # A positive-part correction on each eigenvector can be certified by
    # an integer Gram matrix even if the diagonal proposal was suboptimal.
    S = np.sqrt(np.maximum(eig-eig[0], 0.))[:, None]*V.T
    scale = 1024
    while scale:
        B = np.rint(scale*S)
        if n*float(np.max(np.abs(B)))**2 + (scale**2)*np.abs(Q).max() < 2**52:
            C = Q*(scale**2)+B.T @ B
            tr = sum(map(int, C.diagonal()))
            np.fill_diagonal(C, 0.)
            # Sum per row exactly, then reduce in arbitrary-precision ints.
            if np.abs(C).max()*n < 2**52:
                return (tr + sum(map(int, np.abs(C).sum(1))))//(scale**2)
        scale //= 2
    return int(np.abs(Q).sum())


def _geometry(g, contact, exact_limit=16):
    """Label-free exhaustive support for small graphs, certified bounds otherwise."""
    n, m = g.n, g.m
    A = np.zeros((n, n))
    A[g.edges_u, g.edges_v] = A[g.edges_v, g.edges_u] = 1.
    if contact:
        mu = _m7().m5._nulls(g)
    if n <= exact_limit:
        # Complement symmetry is available only for D.
        values = []
        for start in range(0, 1 << (n-1+int(contact)), 4096):
            idx = np.arange(start, min(start+4096, 1 << (n-1+int(contact))))
            lab = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
            k = lab.sum(1).astype(int)
            nb = (1-lab) @ A
            if contact:
                z = (lab*(nb > 0)).sum(1)/np.maximum(1, k)-mu[k]
            else:
                z = (lab*nb).sum(1)/m - 2*k*(n-k)/(n*(n-1))
            values.append((z.min(), z.max()))
        return np.min(values, axis=0)[0], np.max(values, axis=0)[1]
    if contact:
        k = np.arange(1, n)
        d = np.sort(g.degree)
        # Every T with degree >= k must touch B. The n-k B vertices can
        # cover at most the sum of their degrees and no isolated T.
        required = np.maximum(0, k-np.searchsorted(d, k))
        reach = np.minimum(np.count_nonzero(d), np.cumsum(d[::-1])[n-k-1])
        return min(0., np.min(required/k-mu[k])), max(0., np.max(np.minimum(1., reach/k)-mu[k]))
    N = n*(n-1)//2
    # D = x'Qx/(4mN) for x=2y-1. Complementing labels does not change D.
    Q = m*(1.-np.eye(n))-N*A
    return -_spin_upper(-Q)/(4*m*N), _spin_upper(Q)/(4*m*N)


def _enclose(raw, original):
    # Leave room for the evaluation of M7's algebraically equal statistics.
    tight = np.asarray(raw) + np.array([-2.e-13, 2.e-13])
    tight[..., 0] = np.maximum(original[..., 0], tight[..., 0])
    tight[..., 1] = np.minimum(original[..., 1], tight[..., 1])
    return tight


def tight_graph_support(g, estimand="D"):
    """Valid conservative geometric enclosure, independent of field labels.

    Exhaustive extrema for n <= 16 (with outward roundoff padding).
    Larger graphs use bounds that need not be attainable.
    """
    m = _m7()
    _require(estimand in (m.D, m.CONTACT), "unknown graph estimand")
    return tuple(_enclose(_geometry(g, estimand == m.CONTACT),
                          np.asarray(m.support(g, estimand))))


def _tighten(eps, checks):
    cache = {}
    for ep in eps:
        vals = []
        for g in ep.pop.fields:
            key = ep.graph, ep.estimand, g.study, g.core, g.field
            if key not in cache:
                cache[key] = _geometry(g, ep.estimand != "D")
            vals.append(cache[key])
        tight = _enclose(vals, ep.bounds)
        ep.tight = tight
        gap = np.maximum(tight[:, :1]-ep.values, ep.values-tight[:, 1:])
        label = (ep.pop.name, ep.graph, ep.estimand)
        _check(checks, "geometry", ep.values.size, max(0., gap.max()), 1.e-12,
               setting="/".join(label), n_fields=len(vals),
               n_exhaustive=int(np.sum(ep.pop.n <= 16)),
               support_ratio=float((ep.pop.a @ np.diff(tight, axis=1).ravel()) /
                                   (ep.pop.a @ np.diff(ep.bounds, axis=1).ravel())))
    # Test both analytic relaxations against all labelings, including
    # disconnected graphs. These checks are independent of the stored labels.
    inspected = set()
    for ep in eps:
        for g in ep.pop.fields:
            if g.n > 16 or (id(g), ep.estimand) in inspected:
                continue
            inspected.add((id(g), ep.estimand))
            exact = cache[ep.graph, ep.estimand, g.study, g.core, g.field]
            lo, hi = _geometry(g, ep.estimand != "D", exact_limit=0)
            _require(lo <= exact[0]+1.e-13 and hi >= exact[1]-1.e-13, "bad graph bound")
    _check(checks, "relaxations_vs_exhaustive_support", len(inspected), 0., 0.)


def _check(rows, name, n, error, tol, **extra):
    row = dict(check=name, n=n, max_error=error, tolerance=tol,
               passed=bool(np.isfinite(error) and error <= tol), **extra)
    rows.append(row)
    _require(row["passed"], f"failed check {row}")


def verify_eb_supermartingale(a, p, bounds, *, n_grid=10000, alpha=.05):
    """Analytic stationary points and dense verification for every field.

    The checked interval in s covers BOTH signs, ALL EB scales and every
    b in [min(L,0),max(U,0)] before clipping. For any attained s, the
    largest possible h(s,K(l)) over l<=s is h(s,K(s)). We check that
    envelope, the full-range quadratic, and the sign of K' on the grid.

    For the full-range k=K(floor)>q/2, h' has the sign of
      (1-2ks/q)*exp(s-ks^2)-1.
    Wherever the prefactor is positive, its log J=log(1-2ks/q)+s-ks^2
    is strictly concave. J(0)=0, J'(0)<0, J(floor)<0. Its other root
    in (floor,0) is a minimum of h. Elsewhere h'<0 when the prefactor
    is nonpositive. Thus maxima occur at floor, 0 or the upper endpoint.
    For any shorter interval the exact envelope argument above applies.
    Certainty fields contribute identically one.
    """
    a, p, bounds = [np.asarray(t, float) for t in (a, p, bounds)]
    _require(a.ndim == 1 and p.shape == a.shape and bounds.shape == (len(p), 2)
             and (a > 0).all() and ((p > 0) & (p <= 1)).all()
             and (bounds[:, 0] <= bounds[:, 1]).all() and n_grid >= 2
             and 0 < alpha < 1, "bad verification design")
    active = p < 1.
    pa, aa, B = p[active], a[active], bounds[active]
    peaks = np.ones(3)
    derivative = 0.
    bad = 0
    if len(pa):
        _, slopes = _design(aa, pa, B, alpha)
        span = np.maximum(B[:, 1], 0.)-np.minimum(B[:, 0], 0.)
        upper = slopes.max()*(aa/pa)*span
        mesh = np.linspace(0., 1., n_grid)
        for first in range(0, len(pa), 32):
            ix = slice(first, first+32)
            pr = pa[ix, None]
            q = 1.-pr
            lo = RHO*np.log1p(-pr)/pr
            hi = upper[ix, None]
            k = _quadratic(lo, pr)

            def J(s):
                return np.log1p(-2*k*s/q)+s-k*s*s

            bad += np.count_nonzero((2*k <= q) | (J(lo) >= 0.))
            left, right = lo.copy(), np.zeros_like(lo)
            for _ in range(55):
                mid = (left+right)/2
                neg = J(mid) < 0
                left, right = np.where(neg, mid, left), np.where(neg, right, mid)
            stationary = np.hstack([lo, (left+right)/2, np.zeros_like(lo), hi])
            h = q*np.exp(-pr*stationary)+pr*np.exp(q*stationary-k*stationary**2)
            peaks[0] = max(peaks[0], h.max())
            s = lo+(hi-lo)*mesh
            miss = q*np.exp(-pr*s)
            peaks[1] = max(peaks[1], np.max(miss+pr*np.exp(q*s-k*s*s)))
            # K(s) is the least admissible quadratic among all lower
            # endpoints <=s. Reuse the actual production coefficient code.
            kval = _quadratic(s, np.broadcast_to(pr, s.shape))
            peaks[2] = max(peaks[2], np.max(miss+pr*np.exp(q*s-kval*s*s)))
            em = np.expm1(-pr*s)
            dr = -q*em/(pr-q*em)
            violation = np.sign(s)*(s*dr-2*_penalty(s, pr))
            derivative = max(derivative, violation.max())
    error = max(float(peaks.max()-1), float(derivative), float(bad))
    return dict(n_fields=len(a), n_certainty=int((~active).sum()),
                n_active=int(active.sum()), grid_points=n_grid,
                derivative_failures=int(bad), derivative_excess=derivative,
                stationary_max=peaks[0], dense_quadratic_max=peaks[1],
                dense_envelope_max=peaks[2], max_error=error, passed=error <= 1.e-14)


def _check_full_rejection(checks):
    # Two disjoint edges per field. Both edges cross, so D = 1 - 2/3.
    a, p, y = np.full(8, .125), np.full(8, .2), np.full(8, 1/3)
    bounds = np.tile([-2/3, 1/3], (8, 1))
    keep = np.ones((1, 8), bool)
    tails = _new_terms(y, a, p, bounds, keep, np.zeros((1, 8)), (OPT,))[OPT]
    t, logs, prior = tails[0]
    wealth = prior @ np.exp(logs[:, 0]-t/3)
    lo, hi = _invert(tails, bounds[0])
    _check(checks, "full_support_rejection", 1, int(not (wealth > 40 and lo[0] > hi[0])),
           0., ci=OPT, control="zero", n_fields=8, setting=f"D two disjoint edges E+(U)={wealth:.9f}")


def _enumerate_checks():
    """All 32 masks conditional on each order. Recompute independently at
    55 decimal digits using the actual predictable controls and design grid.
    """
    from decimal import Decimal as Dec, localcontext
    from functools import lru_cache

    m = _m7()
    checks = []
    a = np.array([.125, .25, .125, .25, .25])
    p = np.array([.25, .5, .375, .75, .625])
    y = np.array([.25, -.25, .125, -.375, .25])
    x = np.array([.125, -.375, -.125, -.25, .125])
    bounds = np.array([[-.5, .375], [-.5, .25], [-.25, .5], [-.5, .5], [-.25, .375]])
    masks, mass = m.states(p)
    truth = a @ y
    new = (CGF, EB, OPT)
    for starts in (np.arange(5), np.array([0, 2, 3])):
        perms = np.array(list(itertools.permutations(range(len(starts)))))
        keep = np.tile(masks, (len(perms), 1))
        order = np.repeat(perms, len(masks), axis=0)
        beta = m.roi_beta(y, x, a, p, keep, starts, order)
        unit = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(a)]))
        rank = np.argsort(order, axis=1)[:, unit]
        changes = comparisons = diffs = 0
        for t in range(len(starts)):
            future = rank >= t
            altered = keep ^ future
            changed_y = np.where(future, -y+.0625, y)
            changed = m.roi_beta(changed_y, x, a, p, altered, starts, order)
            inspect = rank <= t
            diffs += int(np.count_nonzero(beta[inspect] != changed[inspect]))
            comparisons += int(inspect.sum())
            changes += int(np.count_nonzero(beta[~inspect] != changed[~inspect]))
        _require(changes > 0, "corruption test is inert")
        _check(checks, "active_future_corruption", comparisons, diffs, 0.,
               n_permutations=len(perms), n_masks=32, changed_later=changes, diffs=diffs)
        for learned in (False, True):
            control = beta*x if learned else np.zeros_like(beta)
            terms = _new_terms(y, a, p, bounds, keep, control, new)
            for name, bnd, grid in (("E_m7", bounds, m.PRIMARY), ("E_grid", bounds, GRID)):
                z = m.e_terms(a, p, y, bnd, keep, control*0, x*0, grid)
                h = m.e_terms(a, p, y, bnd, keep, control, x, grid)
                prior = GRID_PRIOR if name == "E_grid" else np.ones(1)
                if learned:
                    z = m.mixture(z, h)
                    prior = np.tile(prior/2, 2)
                terms[name] = [(t, v, prior) for t, v in z]
            for name, tails in terms.items():
                peak = mix_peak = err = 0.
                for t, logs, prior in tails:
                    means = np.exp(logs-t[:, None]*truth).reshape(len(t), -1, 32) @ mass
                    peak = max(peak, means.max())
                    mix_peak = max(mix_peak, (prior @ means).max())
                    err = max(err, np.abs(means-1).max() if name not in (EB, CGF)
                              else np.maximum(0., means-1).max())
                _check(checks, "float64_enumeration", len(keep), err, 1.e-14,
                       ci=name, control="adaptive" if learned else "zero", n_masks=32,
                       n_permutations=len(perms), max_E=peak, max_mix_E=mix_peak)
            if not learned:
                continue
            with localcontext() as ctx:
                ctx.prec = 55
                zero, one, rho = Dec(0), Dec(1), Dec("0.9")
                weights = np.array([Dec(float(z)) for z in mass])
                # Index the few distinct control values per field across all
                # orders and draws. Decimal factors are shared only on equality.
                unique = [np.unique(col, return_inverse=True) for col in control.T]

                @lru_cache(None)
                def factor(i, val, slope):
                    w, pr, Y, b, t = map(Dec.from_float, map(float, (a[i], p[i], y[i], val, slope)))
                    q = one-pr
                    L, U = map(Dec.from_float, map(float, bounds[i]))
                    left, right = sorted((t*w*(L-b)/pr, t*w*(U-b)/pr))
                    s = t*w*(Y-b)/pr
                    g = lambda u: pr*(q*u).exp()+q*(-pr*u).exp()
                    norm = max(g(left), g(right))
                    cgf = ((-pr*s).exp()/norm, (q*s).exp()/norm)
                    shift = max(zero, rho*q.ln()/pr-left)
                    l, ss = left+shift, s+shift
                    miss = (-pr*ss).exp()
                    k = (q*l-((one-q*(-pr*l).exp())/pr).ln())/(l*l) if l else q/2
                    return (cgf, (miss, (q*ss-k*ss**2).exp()), (miss, (one-q*miss)/pr))

                high = [zero]*3
                mix = [zero]*3
                err = [zero]*3
                diff = [0.]*3
                for tail in (0, 1):
                    for j, name in enumerate(new):
                        slopes, logs, prior = terms[name][tail]
                        weighted = np.zeros(len(perms), dtype=object)
                        denom = zero
                        for slope, line, weight in zip(slopes, logs, prior):
                            wealth = np.full(len(keep), one, dtype=object)
                            for i, (vals, idx) in enumerate(unique):
                                table = np.array([factor(i, v, slope)[j] for v in vals], dtype=object)
                                wealth *= table[idx, keep[:, i].astype(int)]
                            mu = wealth.reshape(-1, 32) @ weights
                            high[j] = max(high[j], mu.max())
                            err[j] = max(err[j], mu.max()-one)
                            if name == OPT:
                                err[j] = max(err[j], one-mu.min())
                            wt = Dec.from_float(float(weight))
                            weighted += wt*mu
                            denom += wt
                            diff[j] = max(diff[j], np.max(abs(np.log(wealth.astype(float)) -
                                                               (line-slope*truth))))
                        mix[j] = max(mix[j], weighted.max()/denom)
                for j, name in enumerate(new):
                    _check(checks, "decimal55_enumeration", len(keep), float(err[j]), 1.e-15,
                           ci=name, control="adaptive", n_masks=32, n_permutations=len(perms),
                           max_E=float(high[j]), max_mix_E=float(mix[j]))
                    _check(checks, "float_log_vs_decimal55", len(keep)*2*len(PRIOR),
                           diff[j], 1.e-11, ci=name, n_permutations=len(perms))
    # Public inference must not read an omitted outcome, even as a NaN.
    for name in new:
        diffs = 0
        for mask in masks:
            args = (a, p, bounds, mask, x, starts, perms[-1])
            known = exact_eb_evalue_ci(y, *args, method=name)
            hidden = exact_eb_evalue_ci(np.where(mask, y, np.nan), *args, method=name)
            diffs += int(np.count_nonzero(np.array(known) != hidden))
        _check(checks, "unobserved_mask_corruption", len(masks)*2, diffs, 0., ci=name, diffs=diffs)
    _check_full_rejection(checks)
    return checks


def _intervals(m, y, a, p, original, tight, keep, x=None, beta=None, zero=None):
    """Paired intervals, sharing the pure M7 arms across all predictors."""
    pure = x is None
    if pure:
        x = np.zeros_like(y)
    control = np.zeros_like(keep, float) if pure else beta*x
    theta, var = m.roi_estimate(y, a, p, keep, control)
    half = m.Z95*np.sqrt(var)
    result = {"Wald": (theta-half, theta+half)}
    old = m.e_terms(a, p, y, original, keep, control, x, m.PRIMARY)
    tighter = m.e_terms(a, p, y, tight, keep, control, x, np.r_[m.PRIMARY, GRID])
    arms = (old, tighter)
    if not pure:
        old = m.mixture(zero[0], old)
    result["E_m7"] = m.invert(old, _support(y, a, p, original))
    support = _support(y, a, p, tight)
    for name, sl, prior in (("E_m7_tight", slice(0, 1), np.ones(1)),
                            ("E_grid", slice(1, None), GRID_PRIOR)):
        pieces = [(t[sl], z[sl]) for t, z in tighter]
        if not pure:
            reference = [(t[sl], z[sl]) for t, z in zero[1]]
            pieces = m.mixture(reference, pieces)
            prior = np.tile(prior*.5, 2)
        result[name] = _invert([(t, z, prior) for t, z in pieces], support)
    terms = _new_terms(y, a, p, tight, keep, control[:1] if pure else control, (CGF, EB, OPT))
    for name, tails in terms.items():
        result[name] = _invert(tails, support)
    return result, arms


def _combine(blocks):
    return {k: np.concatenate([b[k] for b in blocks], axis=1) for k in METHODS}


def _summary(meta, result, reference, truth, proxy, supports, observed, direction):
    """Event 1: lower > proxy. Event 2: upper < 0. Never count empty sets."""
    rows = []
    baseline = np.maximum(0., result["E_m7"][1]-result["E_m7"][0]).mean()
    for name in METHODS:
        lo, hi = result[name]
        valid = lo <= hi
        covered = (lo <= truth) & (truth <= hi)
        widths = np.maximum(0., hi-lo)
        ht = reference[name]
        ht_width = np.maximum(0., ht[1]-ht[0])
        width = widths.mean()
        exact = name != "Wald"
        e1 = np.mean(valid & (lo > proxy)) if proxy is not None else NA
        e2 = np.mean(valid & (hi < 0))
        power = e2 if direction == "segregation" else (e1 if direction != "none" else NA)
        sl, su = supports[int(name != "E_m7")]
        span = su-sl
        # Keep the separate deterministic observed-support refinement visible.
        # No such change is made to the reported M7 or Wald intervals.
        known = observed[int(name != "E_m7")]
        il, iu = np.maximum(lo, known[:, 0]), np.minimum(hi, known[:, 1])
        ok = il <= iu
        _require(np.isfinite(lo).all() and np.isfinite(hi).all(), "invalid interval")
        ratio = width / ht_width.mean() if ht_width.mean() > 0 else NA
        rows.append(dict(**meta, ci=name, finite_sample=exact, n_mc=len(lo),
                         direction=direction, theta_true=truth,
                         theta_proxy=np.mean(proxy) if proxy is not None else NA,
                         event1_alternative_fraction=np.mean(truth > proxy) if proxy is not None else NA,
                         event2_alternative=truth < 0,
                         coverage=covered.mean(), misses=int((~covered).sum()),
                         mc_se_coverage=np.sqrt(covered.mean()*(1-covered.mean())/len(lo)),
                         below_95=covered.mean() < .95, empty_count=int((~valid).sum()),
                         width=width, mc_se_width=widths.std(ddof=1)/np.sqrt(len(lo)),
                         width_reduction_vs_m7_pct=100*(1-width/baseline) if baseline > 0 else NA,
                         paired_ht_width=ht_width.mean(), gppi_over_ht_width=ratio
                         if meta["method"] != "coupled_HT_no_AI" else NA,
                         mc_se_width_diff_vs_ht=(widths-ht_width).std(ddof=1)/np.sqrt(len(lo)),
                         event1_prob=e1, event2_prob=e2, power=power,
                         support_width=span if exact else NA,
                         width_over_support=width/span if exact and span > 0 else NA,
                         support_saturation_fraction=np.mean((lo <= sl+1.e-12) & (hi >= su-1.e-12))
                         if exact and span > 0 else NA,
                         intersect_width=np.maximum(0., iu-il).mean() if exact else NA,
                         intersect_event1_prob=np.mean(ok & (il > proxy))
                         if exact and proxy is not None else NA,
                         intersect_event2_prob=np.mean(ok & (iu < 0)) if exact else NA))
    return rows


def _verify_design(checks, label, a, p, tight):
    res = verify_eb_supermartingale(a, p, tight)
    err = res.pop("max_error")
    res.pop("passed")
    _check(checks, "dense_and_derivative", res["n_active"]*res["grid_points"],
           err, 1.e-14, setting=label, **res)


def _cohort(ep, f, simulation, draws):
    m = _m7()
    pop = ep.pop
    a, y, p = pop.a, ep.y, pop.design(f)
    checks = []
    if not simulation:
        _verify_design(checks, f"{pop.name}/{ep.graph}/{ep.estimand}/{f}", a, p, ep.tight)
    groups = [(k, c) for k, c in m.settings(ep) if pop.name != m.LUNG or (k != m.PURE) == simulation]
    results = {k: [] for k, c in groups if len(c)}
    ht, obs, proxy = [], [], {k: [] for k in results}
    supports = [_support(y, a, p, b) for b in (ep.bounds, ep.tight)]
    for rep, offset, size in m.batches(draws, m.REPS if simulation else 1):
        tag = (pop.name, f, "simulation" if simulation else "real", offset)
        keep = m.rng("roi", *tag).random((size, len(y))) < p
        order = m.rng("order", *tag).random((size, len(pop.starts))).argsort(axis=1)
        args = (m, y, a, p, ep.bounds, ep.tight, keep)
        pure, zero = _intervals(*args)
        ht.append(pure)
        obs.append([_observed_support(y, a, b, keep) for b in (ep.bounds, ep.tight)])
        for key, cols in groups:
            if len(cols):
                x = ep.values[:, cols[rep]]
                proxy[key].append(np.full(size, a @ x))
                beta = m.roi_beta(y, x, a, p, keep, pop.starts, order)
                results[key].append(_intervals(*args, x, beta, zero)[0])
    rows = []
    ht = _combine(ht)
    pooled = np.concatenate(obs, axis=1)
    for key, cols in groups:
        metadata = m.metadata(ep, f, p, key, cols)
        direction, _ = m.contrasts(ep, key, metadata["theta_proxy"])
        del metadata["theta_true"], metadata["theta_proxy"]
        thresh = np.concatenate(proxy[key]) if len(cols) else None
        for method in ((m.HT, m.GPPI) if len(cols) else (m.HT,)):
            selected = ht if method == m.HT else _combine(results[key])
            rows.extend(_summary(dict(**metadata, method=method), selected, ht, a @ y,
                                 thresh, supports, pooled, direction))
    return rows, checks


def _secondary(ep, f, draws=2000):
    """Same within-unit budget, earlier-unit training, and RNG tags as M7."""
    m = _m7()
    pop = ep.pop
    lung = pop.name == m.LUNG
    counts = np.diff(np.r_[pop.starts, len(pop.a)])
    idx = np.repeat((counts >= 6) | lung, counts)
    unit = pop.units[idx]
    starts = np.flatnonzero(np.r_[True, unit[1:] != unit[:-1]])
    n, a = pop.n[idx], pop.a[idx]
    a = a / a.sum()
    p = m.probabilities(a, n, unit, f)
    y, original, tight = ep.y[idx], ep.bounds[idx], ep.tight[idx]
    proxies = [(key, ep.values[idx][:, cols]) for key, cols in m.settings(ep)
               if not lung or key == ("sim_95", "iid")]
    batches = []
    for rep, offset, size in m.batches(draws, m.REPS if lung else 1, chunk=2000):
        tag = ("secondary", pop.name, f, offset)
        order = m.rng("order", *tag).random((size, len(starts))).argsort(axis=1)
        keep = m.rng("roi", *tag).random((size, len(y))) < p
        fits = [(key, X[:, rep], m.roi_beta(y, X[:, rep], a, p, keep, starts, order))
                for key, X in proxies]
        batches.append((keep, fits))
    rows, checks = [], []
    for i, j in zip(starts, np.r_[starts[1:], len(y)]):
        sl = slice(i, j)
        w = a[sl] / a[sl].sum()
        truth = w @ y[sl]
        _verify_design(checks, f"{pop.name}/{ep.graph}/{unit[i]}/{f}", w, p[sl], tight[sl])
        ref = (original[sl], tight[sl])
        supports = [_support(y[sl], w, p[sl], b) for b in ref]
        obs, ht = [], []
        proxy = {key: [] for key, _ in proxies}
        results = {key: [] for key, _ in proxies}
        for keep, fits in batches:
            args = (m, y[sl], w, p[sl], *ref, keep[:, sl])
            pure, zero = _intervals(*args)
            ht.append(pure)
            obs.append([_observed_support(y[sl], w, b, keep[:, sl]) for b in ref])
            for key, x, beta in fits:
                proxy[key].append(np.full(len(keep), w @ x[sl]))
                results[key].append(_intervals(*args, x[sl], beta[:, sl], zero)[0])
        ht = _combine(ht)
        pooled = np.concatenate(obs, axis=1)
        for key in [m.PURE, *results]:
            unassisted = key == m.PURE
            selected = ht if unassisted else _combine(results[key])
            thresh = None if unassisted else np.concatenate(proxy[key])
            meta = dict(dataset=pop.name, study=pop.study[idx][i], graph=ep.graph,
                        estimand=ep.estimand, unit="core" if lung else "patient", unit_id=unit[i],
                        n_eligible=len(starts), n_fields=j-i, n_cells=n[sl].sum(),
                        n_certainty=int((p[sl] == 1).sum()), expected_cells=p[sl] @ n[sl],
                        f=f, model=key[0], rule=key[1], method=m.HT if unassisted else m.GPPI)
            rows.extend(_summary(meta, selected, ht, truth, thresh, supports, pooled, "segregation"))
    return rows, checks


def _compare_m7(m, df, secondary, checks):
    """Assert the full setting denominator and replay the two saved controls."""
    import pandas as pd

    keys = ["dataset", "graph", "estimand", "model", "rule", "f", "method"]
    if secondary:
        keys.append("unit_id")
    expected = 1710 if secondary else 117
    scope = "unit" if secondary else "cohort"
    _require(len(df) == expected*len(METHODS) and not df.duplicated(keys+["ci"]).any(),
             f"{scope} incomplete or duplicate")
    if secondary:
        ref = pd.read_csv(m.RESULTS/"m7_patient_recovery.csv.gz")
        ref = ref.rename(columns={"D_true": "theta_true", "e_segregation_power": "e_power",
                                  "wald_segregation_power": "wald_power"})
    else:
        ref = pd.read_csv(m.RESULTS/"m7_recovery_coverage.csv")
        ref = ref[ref.method.isin((m.GPPI, m.HT))]
        events = pd.read_csv(m.RESULTS/"m7_directional_recovery.csv")
        ref = ref.merge(events[keys+["e_power", "wald_power"]], on=keys, how="left", validate="1:1")
    ref = ref.set_index(keys, verify_integrity=True)
    _require(len(ref) == expected, "changed M7 reference")
    for name in METHODS:
        d = df[df.ci == name].set_index(keys, verify_integrity=True).loc[ref.index]
        _require(len(d) == expected and (d.n_mc == ref.n_mc).all(), "MC denominator")
        if name == "E_m7" or name == "Wald":
            prefix = "e_" if name == "E_m7" else "wald_"
            for field in ("coverage", "width", "power", "theta_true"):
                a = d[field].to_numpy()
                b = ref[field if field == "theta_true" else prefix+field].to_numpy()
                _require(np.array_equal(np.isnan(a), np.isnan(b)), "M7 event mismatch")
                _check(checks, "replay_"+field, int(np.isfinite(b).sum()),
                       float(np.nanmax(np.abs(a-b))), 1.e-12, setting=scope, ci=name)
        # Retain every failure, even if a finite Monte Carlo frequency is
        # compatible with 95%. The Wald comparator is deliberately ungated.
        if name != "Wald":
            bad = int(d.below_95.sum())
            checks.append(dict(check="empirical_coverage", n=len(d), setting=scope, ci=name,
                               min_coverage=d.coverage.min(), below_95=bad,
                               max_error=max(0., .95-d.coverage.min()), tolerance=0., passed=bad == 0))


def main():
    import pandas as pd

    start = time.monotonic()
    m = _m7()
    checks = _enumerate_checks()
    eps = m.load_endpoints([])
    _tighten(eps, checks)
    print(f"Enumeration and geometry verified in {time.monotonic()-start:.1f}s", flush=True)
    jobs = [(ep, f) for ep in eps for f in m.BUDGETS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        cohort = [pool.submit(_cohort, ep, f, False, 10000) for ep, f in jobs]
        cohort += [pool.submit(_cohort, ep, f, True, m.REPS*1000)
                   for ep, f in jobs if ep.pop.name == m.LUNG]
        unit = [pool.submit(_secondary, ep, f) for ep, f in jobs
                if ep.estimand == m.D and ep.pop.name != m.ORION]
        frames = []
        for secondary, tasks in ((False, cohort), (True, unit)):
            rows = []
            for i, task in enumerate(tasks, 1):
                block, verified = task.result()
                rows.extend(block)
                checks.extend(verified)
                print(f"{'unit' if secondary else 'cohort'} {i}/{len(tasks)} "
                      f"{len(rows)//len(METHODS)} settings, {time.monotonic()-start:.1f}s", flush=True)
            df = pd.DataFrame(rows)
            _compare_m7(m, df, secondary, checks)
            print(df.groupby("ci").agg(min_coverage=("coverage", "min"),
                                       below_95=("below_95", "sum"), mean_width=("width", "mean")))
            frames.append(df)
    checks = pd.DataFrame(checks)
    for frame, name in zip([*frames, checks], ("m9_width_power_comparison.csv",
                                              "m9_single_unit_comparison.csv.gz",
                                              "m9_exact_checks.csv"), strict=True):
        path = m.RESULTS/name
        _require(not path.is_symlink() and not m.RESULTS.is_symlink() and path.parent.resolve() == m.RESULTS.resolve(),
                 "unexpected output path")
        compress = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(path, index=False, na_rep="NA", compression=compress)
    print(f"Saved M9 results after {time.monotonic()-start:.1f}s", flush=True)
    _require(checks.passed.all(), "empirical coverage below 95%, see saved failures")


if __name__ == "__main__":
    main()

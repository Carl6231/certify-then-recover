"""Module M1: Exact partial-identification theory, 4-stage certified solver, and sign-certification radii.

Implements:
  - Exact 8-20 um spatial cell graph construction verified against Round 38 adjacency tables.
  - Exact mixing statistic D(y) = H(y) - H_mix(k(y)) and exact hypergeometric null variance sigma_mix^2(G, k).
  - Certified 4-stage optimizer (analytic outer bound -> primal local search -> exact BnB -> HiGHS MILP
    with exact one-hot b_t linearization, degree-cardinality cuts, and violated triangle cuts) for both
    Forward-Audit and Inverse-Deployment (L0 count budgets, L1 cell-risk budget, L2 dyadic error-correlation).
  - Exact sign-certification radius r_*(z; 0) and margin radii r_*^band(0.05), r_*^opp(0.05), r_*^Z(2.0).
  - Exhaustive brute-force verification suite on small fields (n <= 14).
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
from dataclasses import dataclass, field as dc_field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix
from scipy.spatial.distance import pdist

from certify_then_recover.stats_utils import R38_RESULTS, RESULTS, STUDIES, seed

SCORE_COLS = ("vm_CD3", "vm_CD45", "vm_nuclei", "actual_T", "projected_T", "stain", "morph_center")
STATUS_MIXED = "certified_mixed"
STATUS_SEGREGATED = "certified_segregated"
STATUS_NON_ID = "proved_non_identifiable"
STATUS_UNDECIDED = "computationally_undecided"


@dataclass
class FieldGraph:
    """Undirected 8-20 um spatial proximity graph for a single tissue field."""

    study: str
    patient: str
    core: str
    field: str
    site: str
    fine: bool
    phase: bool
    n: int
    m: int
    edges_u: np.ndarray        # int32, shape (m,)
    edges_v: np.ndarray        # int32, shape (m,)
    edge_dist: np.ndarray      # float64, shape (m,)
    degree: np.ndarray         # int32, shape (n,)
    adj: list[np.ndarray]      # length n, neighbor vertex indices
    inc: list[list[tuple[int, int]]]  # length n, (neighbor, edge_idx)
    y_true: np.ndarray         # int8 (0/1), shape (n,)
    ties: np.ndarray           # uint64, shape (n,)
    scores: dict[str, np.ndarray]
    xy: np.ndarray             # float64, shape (n, 2)
    cid: np.ndarray            # int64, shape (n,)
    _triangles: np.ndarray | None = dc_field(default=None, repr=False)
    _sigma_cache: np.ndarray | None = dc_field(default=None, repr=False)
    _hmix_cache: np.ndarray | None = dc_field(default=None, repr=False)

    @property
    def triangles(self) -> np.ndarray:
        """Lazily enumerated edge-index triples (e_ij, e_jk, e_ik) for all triangles in G."""
        if self._triangles is None:
            adj_sets = [set(int(nb) for nb in self.adj[i]) for i in range(self.n)]
            edge_id = {(int(u), int(v)): idx for idx, (u, v) in enumerate(zip(self.edges_u, self.edges_v))}
            tris = []
            for idx, (u, v) in enumerate(zip(self.edges_u, self.edges_v)):
                iu, iv = int(u), int(v)
                common = adj_sets[iu].intersection(adj_sets[iv])
                for w in common:
                    if w > iv:
                        tris.append((idx, edge_id[(iu, w)], edge_id[(iv, w)]))
            self._triangles = np.asarray(tris, dtype=np.int32).reshape((-1, 3))
        return self._triangles

    @property
    def hmix_table(self) -> np.ndarray:
        """H_mix(k) for k = 0..n."""
        if self._hmix_cache is None:
            ks = np.arange(self.n + 1, dtype=float)
            self._hmix_cache = 2.0 * ks * (self.n - ks) / (self.n * (self.n - 1))
        return self._hmix_cache

    @property
    def sigma_table(self) -> np.ndarray:
        """Exact hypergeometric null SD sigma_mix(G, k) for k = 0..n."""
        if self._sigma_cache is None:
            self._sigma_cache = np.array(
                [np.sqrt(hypergeom_null_var(self.n, self.m, self.degree, k)) for k in range(self.n + 1)],
                dtype=float,
            )
        return self._sigma_cache


@dataclass
class BoundsResult:
    """Certified primal/dual bounds and strict 4-way status for partial identification."""

    L_dual: float
    L_primal: float
    U_primal: float
    U_dual: float
    status: str
    H_min_dual: float
    H_min_primal: float
    H_max_primal: float
    H_max_dual: float
    witness_min: np.ndarray | None
    witness_max: np.ndarray | None
    stage_decided: int
    runtime_sec: float
    milp_status_min: int | None = None
    milp_status_max: int | None = None
    n_cuts_min: int = 0
    n_cuts_max: int = 0
    infeasible: bool = False


@dataclass
class RadiusResult:
    """Exact sign-certification radius and witness configuration.

    Invariant:
      - certified_exact=True and radius is not None: radius_lb == radius (exact minimum).
      - certified_exact=True and method=='unreachable': radius is None, radius_lb == n + 1.
      - certified_exact=False (method=='undecided'): radius_lb <= r_* <= radius (or None if no witness).
    """

    radius: int | None      # Exact minimum if certified_exact, constructive upper bound if undecided, None if unreachable/no witness
    certified_exact: bool   # True iff exact minimum (or unreachability) is proved
    method: str             # 'trivial' | 'trivial_zero' | 'bnb' | 'milp' | 'bsearch' | 'unreachable' | 'undecided'
    witness_y: np.ndarray | None
    witness_D: float
    witness_Z: float
    runtime_sec: float
    nodes_visited: int = 0
    radius_lb: int = 0      # Strictly proved integer lower bound on r_* (n + 1 when unreachable)


def build_edges(xy: np.ndarray, d_min: float = 8.0, d_max: float = 20.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build undirected edges with Euclidean distance in [d_min, d_max] (matches R38 common.edges)."""
    n = len(xy)
    a, b = np.triu_indices(n, 1)
    dis = pdist(xy)
    ok = (dis >= d_min) & (dis <= d_max)
    return a[ok].astype(np.int32), b[ok].astype(np.int32), dis[ok].astype(np.float64)


def ranked_labels(scores: np.ndarray, k: int, ties: np.ndarray) -> np.ndarray:
    """Top-k binary labels with deterministic tie-breaking (bit-for-bit match to R38 common.ranked)."""
    s = np.asarray(scores, dtype=float)
    assert np.isfinite(s).all()
    order = np.lexsort((ties, -s))
    out = np.zeros(len(s), dtype=np.int8)
    out[order[:k]] = 1
    assert int(out.sum()) == k
    return out


def h_mix(n: int, k: int) -> float:
    """Exact expected heterotypic edge fraction under uniform permutation of k ones among n nodes."""
    if n < 2 or k <= 0 or k >= n:
        return 0.0
    return float(2.0 * k * (n - k) / (n * (n - 1)))


def hypergeom_null_var(n: int, m: int, degree: np.ndarray, k: int) -> float:
    """Exact variance of H(Y) under uniform random permutation of k ones on fixed graph G."""
    if m <= 0 or n < 2 or k <= 0 or k >= n:
        return 0.0
    p1 = 2.0 * k * (n - k) / (n * (n - 1))
    n0 = float(m)
    deg = np.asarray(degree, dtype=np.float64)
    n1 = float(np.sum(deg * (deg - 1.0)))
    n2 = float(m) * float(m) - n0 - n1
    p_adj = 0.5 * p1 if n >= 3 else 0.0
    if n >= 4 and k >= 2 and (n - k) >= 2:
        p_disj = (
            4.0
            * k
            * (k - 1)
            * (n - k)
            * (n - k - 1)
            / (n * (n - 1) * (n - 2) * (n - 3))
        )
    else:
        p_disj = 0.0
    e2 = (n0 * p1 + n1 * p_adj + n2 * p_disj) / (float(m) * float(m))
    var = e2 - p1 * p1
    assert var >= -1e-11, f"Negative hypergeometric variance: {var}"
    return max(0.0, float(var))


def heterotypic_fraction(graph: FieldGraph, labels: np.ndarray) -> float:
    """Heterotypic edge fraction H(y) on G."""
    y = np.asarray(labels, dtype=np.int8)
    return float(np.mean(y[graph.edges_u] != y[graph.edges_v]))


def mixing_stats(graph: FieldGraph, labels: np.ndarray) -> dict[str, float | int]:
    """Compute k, H, H_mix, D = H - H_mix, sigma_mix, and standardized Z = D / sigma_mix."""
    y = np.asarray(labels, dtype=np.int8)
    k = int(y.sum())
    h = heterotypic_fraction(graph, y)
    hm = float(graph.hmix_table[k])
    d = h - hm
    sig = float(graph.sigma_table[k])
    z = (d / sig) if sig > 1e-12 else 0.0
    return {"k": k, "H": h, "H_mix": hm, "D": d, "sigma_mix": sig, "Z": z}


def dyadic_error_corr(graph: FieldGraph, x: np.ndarray, p_err: np.ndarray) -> float:
    """Standardized dyadic error correlation rho_err(x) across edges of G."""
    xf = np.asarray(x, dtype=float)
    pf = np.asarray(p_err, dtype=float)
    u, v = graph.edges_u, graph.edges_v
    num = float(np.sum((xf[u] - pf[u]) * (xf[v] - pf[v])))
    den = float(np.sum(np.sqrt(np.clip(pf[u] * (1.0 - pf[u]) * pf[v] * (1.0 - pf[v]), 0.0, None))))
    if den <= 1e-15:
        return 0.0
    return num / den


def load_fields(studies: Sequence[str] = STUDIES, verify_against_r38: bool = True) -> list[FieldGraph]:
    """Load all 686 fields from Round 38 cell tables and build exact 8-20 um graphs."""
    graphs: list[FieldGraph] = []
    for study in studies:
        df = pd.read_csv(R38_RESULTS / f"{study}_cells.csv.gz", float_precision="round_trip")
        adj_check = None
        if verify_against_r38:
            adj_df = pd.read_csv(R38_RESULTS / f"{study}_adjacency.csv.gz")
            adj_check = adj_df[adj_df["model"] == "vm_CD3"].set_index("field")
        for fname, g in df.groupby("field", sort=True):
            xy = g[["xum", "yum"]].to_numpy(dtype=np.float64)
            eu, ev, ed = build_edges(xy)
            n = len(g)
            m = len(eu)
            assert m > 0, f"Empty graph in {study}/{fname}"
            if adj_check is not None:
                assert n == int(adj_check.loc[fname, "cells"]), f"Cell count mismatch in {study}/{fname}"
                assert m == int(adj_check.loc[fname, "edges"]), f"Edge count mismatch in {study}/{fname}"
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
            row0 = g.iloc[0]
            scores = {col: g[col].to_numpy(dtype=np.float64) for col in SCORE_COLS if col in g.columns}
            graphs.append(
                FieldGraph(
                    study=str(study),
                    patient=str(row0["patient"]),
                    core=str(row0["core"]),
                    field=str(fname),
                    site=str(row0["site"]),
                    fine=bool(row0["fine"]),
                    phase=bool(row0["phase"]),
                    n=n,
                    m=m,
                    edges_u=eu,
                    edges_v=ev,
                    edge_dist=ed,
                    degree=deg,
                    adj=adj_arrs,
                    inc=inc_lists,
                    y_true=g["labelT"].to_numpy(dtype=np.int8),
                    ties=g["ties"].to_numpy(dtype=np.uint64),
                    scores=scores,
                    xy=xy,
                    cid=g["cid"].to_numpy(dtype=np.int64),
                )
            )
    return graphs


def _flip_budgets(z: np.ndarray, mode: str, b_fp: int, b_fn: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Map (mode, b_fp, b_fn) onto flips of z==1 (b10) and z==0 (b01)."""
    z_int = np.asarray(z, dtype=np.int8)
    idx1 = np.where(z_int == 1)[0]
    idx0 = np.where(z_int == 0)[0]
    if mode == "inverse":
        # z = y_hat; FP flips 1->0, FN flips 0->1
        b10 = int(b_fp)
        b01 = int(b_fn)
    elif mode == "forward":
        # z = y_true; FP flips 0->1, FN flips 1->0
        b10 = int(b_fn)
        b01 = int(b_fp)
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected 'inverse' or 'forward')")
    return b10, b01, idx1, idx0


def _edge_gain_arrays(graph: FieldGraph, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute s_ij = 1 - 2|z_i - z_j|, single-flip gains g_i, and per-node same/diff neighbor degrees."""
    z_int = np.asarray(z, dtype=np.int8)
    s_edge = np.where(z_int[graph.edges_u] == z_int[graph.edges_v], 1, -1).astype(np.int32)
    g = np.zeros(graph.n, dtype=np.int32)
    d_pos = np.zeros(graph.n, dtype=np.int32)
    d_neg = np.zeros(graph.n, dtype=np.int32)
    np.add.at(g, graph.edges_u, s_edge)
    np.add.at(g, graph.edges_v, s_edge)
    pos_mask = s_edge == 1
    np.add.at(d_pos, graph.edges_u[pos_mask], 1)
    np.add.at(d_pos, graph.edges_v[pos_mask], 1)
    neg_mask = ~pos_mask
    np.add.at(d_neg, graph.edges_u[neg_mask], 1)
    np.add.at(d_neg, graph.edges_v[neg_mask], 1)
    return s_edge, g, d_pos, d_neg


def _analytic_outer_bounds(
    graph: FieldGraph,
    z: np.ndarray,
    b10: int,
    b01: int,
    exact_counts: bool,
    b_total: int | None,
) -> tuple[float, float, float, float]:
    """Stage 1: Certified instant analytic outer bounds on D(y) and H(y)."""
    n, m = graph.n, graph.m
    k0 = int(z.sum())
    h0 = heterotypic_fraction(graph, z)
    if exact_counts:
        k_min = k_max = k0 - b10 + b01
        b_cap = b10 + b01
    else:
        b10_eff = min(b10, k0)
        b01_eff = min(b01, n - k0)
        if b_total is not None:
            b10_eff = min(b10_eff, b_total)
            b01_eff = min(b01_eff, b_total)
        k_min = max(0, k0 - b10_eff)
        k_max = min(n, k0 + b01_eff)
        b_cap = min(b10_eff + b01_eff, b_total if b_total is not None else n)
    if b_cap == 0:
        d0 = h0 - float(graph.hmix_table[k0])
        return d0, d0, h0, h0

    # Degree-sum bound and quadratic g_i / d_pos / d_neg bound
    deg_sorted = np.sort(graph.degree)[::-1]
    max_deg_change = float(deg_sorted[: min(b_cap, n)].sum()) / m

    _, g, d_pos, d_neg = _edge_gain_arrays(graph, z)
    min_terms = g - np.minimum(max(b_cap - 1, 0), d_pos)
    max_terms = g + np.minimum(max(b_cap - 1, 0), d_neg)
    if exact_counts:
        # Must pick b10 from z==1 and b01 from z==0
        idx1 = np.where(z == 1)[0]
        idx0 = np.where(z == 0)[0]
        low_change = (
            (float(np.sort(min_terms[idx1])[:b10].sum()) if b10 > 0 else 0.0)
            + (float(np.sort(min_terms[idx0])[:b01].sum()) if b01 > 0 else 0.0)
        ) / m
        high_change = (
            (float(np.sort(max_terms[idx1])[::-1][:b10].sum()) if b10 > 0 else 0.0)
            + (float(np.sort(max_terms[idx0])[::-1][:b01].sum()) if b01 > 0 else 0.0)
        ) / m
    else:
        neg_sorted = np.sort(np.minimum(min_terms, 0))
        pos_sorted = np.sort(np.maximum(max_terms, 0))[::-1]
        low_change = float(neg_sorted[: min(b_cap, n)].sum()) / m
        high_change = float(pos_sorted[: min(b_cap, n)].sum()) / m

    h_lb = max(0.0, h0 - max_deg_change, h0 + low_change)
    h_ub = min(1.0, h0 + max_deg_change, h0 + high_change)
    hm_slice = graph.hmix_table[k_min : k_max + 1]
    d_lb = h_lb - float(hm_slice.max())
    d_ub = h_ub - float(hm_slice.min())
    return d_lb, d_ub, h_lb, h_ub


def _classify_status(L_dual: float, L_primal: float, U_primal: float, U_dual: float, margin: float, tol: float) -> str:
    """Strict 4-way certification status at decision margin >= 0."""
    if L_dual > margin + tol:
        return STATUS_MIXED
    if U_dual < -margin - tol:
        return STATUS_SEGREGATED
    if np.isfinite(L_primal) and np.isfinite(U_primal) and L_primal <= margin + tol and U_primal >= -margin - tol:
        # At margin == 0: L_primal <= 0 <= U_primal proves non-identifiability of sign.
        # At margin > 0: opposite substantive/margin non-certification when L_primal <= margin and U_primal >= -margin
        return STATUS_NON_ID
    return STATUS_UNDECIDED


def _check_feasibility(
    graph: FieldGraph,
    z: np.ndarray,
    x: np.ndarray,
    b10: int,
    b01: int,
    exact_counts: bool,
    b_total: int | None,
    cell_weights: np.ndarray | None,
    weight_budget: float | None,
    p_err: np.ndarray | None,
    rho_bounds: tuple[float | None, float | None] | None,
    tol: float = 1e-8,
) -> bool:
    """Verify every active constraint on binary flip vector x."""
    c10 = int(x[z == 1].sum())
    c01 = int(x[z == 0].sum())
    if exact_counts:
        if c10 != b10 or c01 != b01:
            return False
    else:
        if c10 > b10 or c01 > b01:
            return False
        if b_total is not None and (c10 + c01) > b_total:
            return False
    if cell_weights is not None and weight_budget is not None:
        if float(np.dot(cell_weights, x)) > weight_budget + tol:
            return False
    if rho_bounds is not None and p_err is not None:
        rho_l, rho_u = rho_bounds
        rho = dyadic_error_corr(graph, x, p_err)
        if rho_l is not None and rho < rho_l - tol:
            return False
        if rho_u is not None and rho > rho_u + tol:
            return False
    return True


def _eval_D_from_x(graph: FieldGraph, z: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Compute (D(y), H(y), y) from flip vector x."""
    y = np.bitwise_xor(z, x)
    h = heterotypic_fraction(graph, y)
    k = int(y.sum())
    d = h - float(graph.hmix_table[k])
    return d, h, y


def _primal_local_search(
    graph: FieldGraph,
    z: np.ndarray,
    b10: int,
    b01: int,
    exact_counts: bool,
    b_total: int | None,
    cell_weights: np.ndarray | None,
    weight_budget: float | None,
    p_err: np.ndarray | None,
    rho_bounds: tuple[float | None, float | None] | None,
    n_restarts: int = 8,
    seed_offset: int = 0,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    """Stage 2: Fast constructive primal local search for min D(y) and max D(y)."""
    n, m = graph.n, graph.m
    idx1 = np.where(z == 1)[0]
    idx0 = np.where(z == 0)[0]
    if exact_counts and (b10 > len(idx1) or b01 > len(idx0) or b10 < 0 or b01 < 0):
        return np.inf, -np.inf, None, None
    b10_eff = min(b10, len(idx1))
    b01_eff = min(b01, len(idx0))

    s_edge, g, _, _ = _edge_gain_arrays(graph, z)
    # Build fast neighbor (j, s_ij) lists
    nb_s: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n):
        nbs = []
        ss = []
        for j, eidx in graph.inc[i]:
            nbs.append(j)
            ss.append(int(s_edge[eidx]))
        nb_s.append((np.asarray(nbs, dtype=np.int32), np.asarray(ss, dtype=np.int32)))

    hmix = graph.hmix_table
    h0_edges = int(np.sum(z[graph.edges_u] != z[graph.edges_v]))
    k0 = int(z.sum())
    has_rho = (rho_bounds is not None) and (p_err is not None)
    has_w = (cell_weights is not None) and (weight_budget is not None)

    rng = np.random.default_rng(seed(("primal", graph.study, graph.field, seed_offset)))

    best_min_d = np.inf
    best_max_d = -np.inf
    best_min_y: np.ndarray | None = None
    best_max_y: np.ndarray | None = None

    def register(x: np.ndarray) -> None:
        nonlocal best_min_d, best_max_d, best_min_y, best_max_y
        if not _check_feasibility(graph, z, x, b10, b01, exact_counts, b_total, cell_weights, weight_budget, p_err, rho_bounds):
            return
        d, _, y = _eval_D_from_x(graph, z, x)
        if d < best_min_d:
            best_min_d = d
            best_min_y = y.copy()
        if d > best_max_d:
            best_max_d = d
            best_max_y = y.copy()

    # Check trivial zero flip if feasible
    register(np.zeros(n, dtype=np.int8))

    if has_rho:
        # Skip unconstrained local search if rho_bounds restricts feasibility; MILP handles L2 exactness
        # Still try a few quick candidates
        n_restarts = min(n_restarts, 4)

    for sense in (-1, 1):  # -1 = minimize D, +1 = maximize D
        for restart in range(n_restarts):
            x = np.zeros(n, dtype=np.int8)
            cur_edges = h0_edges
            cur_k = k0
            cur_c10 = 0
            cur_c01 = 0
            cur_w = 0.0
            # Track incremental edge-flip delta for every vertex i if we toggle x[i]:
            # If x[i]==0 -> 1: delta_e(i) = g[i] - 2 * sum_{j in N(i), x[j]==1} s_ij
            # If x[i]==1 -> 0: delta_e(i) = -(g[i] - 2 * sum_{j in N(i), x[j]==1} s_ij)
            # Maintain a[i] = g[i] - 2 * sum_{j in N(i), x[j]==1} s_ij
            a = g.astype(np.int32).copy()

            def toggle(v: int) -> None:
                nonlocal cur_edges, cur_k, cur_c10, cur_c01, cur_w
                if x[v] == 0:
                    cur_edges += int(a[v])
                    x[v] = 1
                    if z[v] == 1:
                        cur_k -= 1
                        cur_c10 += 1
                    else:
                        cur_k += 1
                        cur_c01 += 1
                    if has_w:
                        cur_w += float(cell_weights[v])
                    nbs, ss = nb_s[v]
                    if len(nbs):
                        a[nbs] -= 2 * ss
                else:
                    cur_edges -= int(a[v])
                    x[v] = 0
                    if z[v] == 1:
                        cur_k += 1
                        cur_c10 -= 1
                    else:
                        cur_k -= 1
                        cur_c01 -= 1
                    if has_w:
                        cur_w -= float(cell_weights[v])
                    nbs, ss = nb_s[v]
                    if len(nbs):
                        a[nbs] += 2 * ss

            if exact_counts:
                # Construct initial feasible solution with exact c10 == b10, c01 == b01
                if restart == 0:
                    # Deterministic greedy on g
                    ord1 = idx1[np.argsort(g[idx1] * (-sense))]
                    ord0 = idx0[np.argsort(g[idx0] * (-sense))]
                elif restart == 1:
                    # Purely greedy sequential selection
                    ord1 = None
                    ord0 = None
                else:
                    ord1 = rng.permutation(idx1)
                    ord0 = rng.permutation(idx0)

                if ord1 is None:
                    # Sequential greedy construction
                    for _ in range(b10):
                        cand = idx1[x[idx1] == 0]
                        best_v = cand[int(np.argmax(a[cand] * sense))]
                        toggle(int(best_v))
                    for _ in range(b01):
                        cand = idx0[x[idx0] == 0]
                        best_v = cand[int(np.argmax(a[cand] * sense))]
                        toggle(int(best_v))
                else:
                    for v in ord1[:b10]:
                        toggle(int(v))
                    for v in ord0[:b01]:
                        toggle(int(v))

                # Swap local search preserving c10 and c01 (and weight budget if active)
                for _ in range(4 * n):
                    improved = False
                    for cls_idx in (idx1, idx0):
                        on = cls_idx[x[cls_idx] == 1]
                        off = cls_idx[x[cls_idx] == 0]
                        if len(on) == 0 or len(off) == 0:
                            continue
                        # Find best single swap (u off, v on)
                        # Turning u off changes edges by -a[u], then turning v on changes by a[v] + 2*s_uv (if adjacent)
                        # Fast exact evaluation of best (u, v) pair among top candidates
                        # Sort on by worst (-a[u]*sense descending) and off by best (a[v]*sense descending)
                        best_gain = 0
                        best_pair = None
                        # Check all pairs if small, else top-24 x top-24
                        if len(on) * len(off) <= 900:
                            on_cand, off_cand = on, off
                        else:
                            on_cand = on[np.argsort(-a[on] * sense)[:24]]
                            off_cand = off[np.argsort(a[off] * sense)[-24:]]
                        for u_v in on_cand:
                            u_i = int(u_v)
                            du = -int(a[u_i])
                            nbs_u, ss_u = nb_s[u_i]
                            # Map adjacent adjustments
                            adj_map = {int(nb): int(sv) for nb, sv in zip(nbs_u, ss_u)}
                            wu = float(cell_weights[u_i]) if has_w else 0.0
                            for v_v in off_cand:
                                v_i = int(v_v)
                                if has_w and (cur_w - wu + float(cell_weights[v_i]) > weight_budget + 1e-9):
                                    continue
                                dv = int(a[v_i]) + 2 * adj_map.get(v_i, 0)
                                delta_e = du + dv
                                if delta_e * sense > best_gain:
                                    best_gain = delta_e * sense
                                    best_pair = (u_i, v_i)
                        if best_pair is not None:
                            toggle(best_pair[0])
                            toggle(best_pair[1])
                            improved = True
                    if not improved:
                        break
                register(x)
            else:
                # Inequality budgets: start from empty (restart 0) or random feasible subset, then 1-flip + swap hill-climb
                if restart > 0:
                    # Random feasible initialization
                    perm = rng.permutation(n)
                    target_flips = int(rng.integers(1, max(2, min(b10_eff + b01_eff, b_total if b_total is not None else n) + 1)))
                    for v in perm:
                        if cur_c10 + cur_c01 >= target_flips:
                            break
                        vi = int(v)
                        if z[vi] == 1 and cur_c10 >= b10_eff:
                            continue
                        if z[vi] == 0 and cur_c01 >= b01_eff:
                            continue
                        if b_total is not None and cur_c10 + cur_c01 >= b_total:
                            continue
                        if has_w and cur_w + float(cell_weights[vi]) > weight_budget + 1e-9:
                            continue
                        toggle(vi)

                # Greedy 1-flip hill climbing on D(y) = cur_edges / m - hmix[cur_k]
                cur_d = cur_edges / m - float(hmix[cur_k])
                for _ in range(4 * n):
                    best_delta = 1e-12
                    best_v = -1
                    for vi in range(n):
                        if x[vi] == 0:
                            if z[vi] == 1 and cur_c10 >= b10_eff:
                                continue
                            if z[vi] == 0 and cur_c01 >= b01_eff:
                                continue
                            if b_total is not None and (cur_c10 + cur_c01) >= b_total:
                                continue
                            if has_w and (cur_w + float(cell_weights[vi]) > weight_budget + 1e-9):
                                continue
                            new_e = cur_edges + int(a[vi])
                            new_k = cur_k - 1 if z[vi] == 1 else cur_k + 1
                        else:
                            new_e = cur_edges - int(a[vi])
                            new_k = cur_k + 1 if z[vi] == 1 else cur_k - 1
                        new_d = new_e / m - float(hmix[new_k])
                        gain = (new_d - cur_d) * sense
                        if gain > best_delta:
                            best_delta = gain
                            best_v = vi
                    if best_v >= 0:
                        toggle(best_v)
                        cur_d = cur_edges / m - float(hmix[cur_k])
                        register(x)
                    else:
                        # Also check 1-for-1 same-class swap when at budget boundary
                        swapped = False
                        for cls_idx in (idx1, idx0):
                            on = cls_idx[x[cls_idx] == 1]
                            off = cls_idx[x[cls_idx] == 0]
                            if len(on) == 0 or len(off) == 0:
                                continue
                            best_g = 0
                            best_p = None
                            on_c = on if len(on) <= 20 else on[np.argsort(-a[on] * sense)[:20]]
                            off_c = off if len(off) <= 20 else off[np.argsort(a[off] * sense)[-20:]]
                            for u_v in on_c:
                                u_i = int(u_v)
                                du = -int(a[u_i])
                                nbs_u, ss_u = nb_s[u_i]
                                adj_map = {int(nb): int(sv) for nb, sv in zip(nbs_u, ss_u)}
                                wu = float(cell_weights[u_i]) if has_w else 0.0
                                for v_v in off_c:
                                    v_i = int(v_v)
                                    if has_w and (cur_w - wu + float(cell_weights[v_i]) > weight_budget + 1e-9):
                                        continue
                                    de = du + int(a[v_i]) + 2 * adj_map.get(v_i, 0)
                                    if de * sense > best_g:
                                        best_g = de * sense
                                        best_p = (u_i, v_i)
                            if best_p is not None:
                                toggle(best_p[0])
                                toggle(best_p[1])
                                cur_d = cur_edges / m - float(hmix[cur_k])
                                register(x)
                                swapped = True
                        if not swapped:
                            break
                register(x)

    return best_min_d, best_max_d, best_min_y, best_max_y


def _solve_milp_direction(
    graph: FieldGraph,
    z: np.ndarray,
    sense: str,  # "min" or "max"
    b10: int,
    b01: int,
    exact_counts: bool,
    b_total: int | None,
    cell_weights: np.ndarray | None,
    weight_budget: float | None,
    p_err: np.ndarray | None,
    rho_bounds: tuple[float | None, float | None] | None,
    time_limit: float = 15.0,
    mip_rel_gap: float = 1e-6,
    tri_cut_rounds: int = 1,
    max_cuts_per_round: int = 300,
) -> tuple[float, float, np.ndarray | None, int, int]:
    """Stage 4: Exact HiGHS MILP for min or max D(y) with exact one-hot b_t, deg-card cuts & triangle cuts.

    Returns (dual_bound_D, primal_D, witness_y, milp_status, n_tri_cuts).
    Note: for sense=='min', dual_bound_D <= true_min <= primal_D;
          for sense=='max', primal_D <= true_max <= dual_bound_D.
    """
    n, m = graph.n, graph.m
    k0 = int(z.sum())
    if exact_counts:
        k_min = k_max = k0 - b10 + b01
        if k_min < 0 or k_min > n or b10 > k0 or b01 > (n - k0) or b10 < 0 or b01 < 0:
            return (np.inf, np.inf, None, 2, 0) if sense == "min" else (-np.inf, -np.inf, None, 2, 0)
    else:
        b10_eff = min(b10, k0)
        b01_eff = min(b01, n - k0)
        if b_total is not None:
            b10_eff = min(b10_eff, b_total)
            b01_eff = min(b01_eff, b_total)
        k_min = max(0, k0 - b10_eff)
        k_max = min(n, k0 + b01_eff)

    fixed_k = (k_min == k_max)
    n_b = 0 if fixed_k else (k_max - k_min + 1)
    has_rho = (rho_bounds is not None) and (p_err is not None) and (
        rho_bounds[0] is not None or rho_bounds[1] is not None
    )
    n_q = m if has_rho else 0

    # Variable layout:
    # [0 .. n-1]             : x_i in {0, 1}
    # [n .. n+m-1]           : e_idx in [0, 1]
    # [n+m .. n+m+n_b-1]     : b_t in {0, 1} for t = k_min..k_max (if not fixed_k)
    # [n+m+n_b .. +n_q-1]    : q_idx = x_u * x_v in [0, 1] (if has_rho)
    off_e = n
    off_b = n + m
    off_q = n + m + n_b
    nvars = off_q + n_q

    sign = 1.0 if sense == "min" else -1.0
    c = np.zeros(nvars, dtype=float)
    c[off_e : off_e + m] = sign / float(m)
    const_offset = 0.0
    if fixed_k:
        const_offset = -float(graph.hmix_table[k_min])
    else:
        for idx_t, t in enumerate(range(k_min, k_max + 1)):
            c[off_b + idx_t] = -sign * float(graph.hmix_table[t])

    integrality = np.zeros(nvars, dtype=np.int8)
    integrality[:n] = 1
    if not fixed_k:
        integrality[off_b : off_b + n_b] = 1

    ci = (1 - 2 * z).astype(float)  # y_i = z_i + ci[i] * x_i

    rr: list[int] = []
    rc: list[int] = []
    rv: list[float] = []
    lhs: list[float] = []
    rhs: list[float] = []
    r = 0

    # (1) FP / FN flip count constraints
    idx1 = np.where(z == 1)[0]
    idx0 = np.where(z == 0)[0]
    if len(idx1):
        rr.extend([r] * len(idx1))
        rc.extend(idx1.tolist())
        rv.extend([1.0] * len(idx1))
        lhs.append(float(b10) if exact_counts else 0.0)
        rhs.append(float(b10))
        r += 1
    elif exact_counts and b10 != 0:
        return (np.inf, np.inf, None, 2, 0) if sense == "min" else (-np.inf, -np.inf, None, 2, 0)

    if len(idx0):
        rr.extend([r] * len(idx0))
        rc.extend(idx0.tolist())
        rv.extend([1.0] * len(idx0))
        lhs.append(float(b01) if exact_counts else 0.0)
        rhs.append(float(b01))
        r += 1
    elif exact_counts and b01 != 0:
        return (np.inf, np.inf, None, 2, 0) if sense == "min" else (-np.inf, -np.inf, None, 2, 0)

    if (not exact_counts) and (b_total is not None):
        rr.extend([r] * n)
        rc.extend(range(n))
        rv.extend([1.0] * n)
        lhs.append(0.0)
        rhs.append(float(b_total))
        r += 1

    # (2) L1 linear cell-risk budget
    if cell_weights is not None and weight_budget is not None:
        w = np.asarray(cell_weights, dtype=float)
        rr.extend([r] * n)
        rc.extend(range(n))
        rv.extend(w.tolist())
        lhs.append(-np.inf)
        rhs.append(float(weight_budget))
        r += 1

    # (3) One-hot b_t constraints if k varies
    if not fixed_k:
        # sum b_t == 1
        rr.extend([r] * n_b)
        rc.extend(range(off_b, off_b + n_b))
        rv.extend([1.0] * n_b)
        lhs.append(1.0)
        rhs.append(1.0)
        r += 1
        # sum_i (z_i + ci_i x_i) - sum_t t b_t == 0  =>  sum ci_i x_i - sum t b_t == -k0
        rr.extend([r] * n)
        rc.extend(range(n))
        rv.extend(ci.tolist())
        rr.extend([r] * n_b)
        rc.extend(range(off_b, off_b + n_b))
        rv.extend([-float(t) for t in range(k_min, k_max + 1)])
        lhs.append(float(-k0))
        rhs.append(float(-k0))
        r += 1

    # (4) Edge-cut linearization constraints
    eu, ev = graph.edges_u, graph.edges_v
    if sense == "min":
        for idx in range(m):
            i, j = int(eu[idx]), int(ev[idx])
            # ci[i] x_i - ci[j] x_j - e <= z[j] - z[i]
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([ci[i], -ci[j], -1.0])
            lhs.append(-np.inf); rhs.append(float(z[j] - z[i])); r += 1
            # -ci[i] x_i + ci[j] x_j - e <= z[i] - z[j]
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([-ci[i], ci[j], -1.0])
            lhs.append(-np.inf); rhs.append(float(z[i] - z[j])); r += 1
        # Exact degree-cardinality tightening cuts for Min-Cut (dramatically tightens LP root bound!)
        for i in range(n):
            di = int(graph.degree[i])
            if di == 0:
                continue
            # Cut 1: sum_{j in N(i)} (y_i + y_j - e_ij) <= 2*min(di, max(0, k_max - 1)) * y_i
            if k_max - 1 < di:
                cap1 = 2 * min(di, max(0, k_max - 1))
                coeff_yi = di - cap1
                const1 = coeff_yi * z[i] + sum(int(z[j]) for j, _ in graph.inc[i])
                rr.append(r); rc.append(i); rv.append(float(coeff_yi * ci[i]))
                for j, eidx in graph.inc[i]:
                    rr.append(r); rc.append(j); rv.append(float(ci[j]))
                    rr.append(r); rc.append(off_e + eidx); rv.append(-1.0)
                lhs.append(-np.inf); rhs.append(float(-const1)); r += 1
            # Cut 2: sum_{j in N(i)} (2 - y_i - y_j - e_ij) <= 2*min(di, max(0, n - k_min - 1)) * (1 - y_i)
            if (n - k_min - 1) < di:
                cap0 = 2 * min(di, max(0, n - k_min - 1))
                coeff_yi0 = cap0 - di
                const0 = coeff_yi0 * z[i] - sum(int(z[j]) for j, _ in graph.inc[i])
                rr.append(r); rc.append(i); rv.append(float(coeff_yi0 * ci[i]))
                for j, eidx in graph.inc[i]:
                    rr.append(r); rc.append(j); rv.append(float(-ci[j]))
                    rr.append(r); rc.append(off_e + eidx); rv.append(-1.0)
                lhs.append(-np.inf); rhs.append(float(cap0 - 2 * di - const0)); r += 1
    else:
        for idx in range(m):
            i, j = int(eu[idx]), int(ev[idx])
            # -ci[i] x_i - ci[j] x_j + e <= z[i] + z[j]
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([-ci[i], -ci[j], 1.0])
            lhs.append(-np.inf); rhs.append(float(z[i] + z[j])); r += 1
            # ci[i] x_i + ci[j] x_j + e <= 2 - z[i] - z[j]
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([ci[i], ci[j], 1.0])
            lhs.append(-np.inf); rhs.append(float(2 - z[i] - z[j])); r += 1
        # Exact degree-cardinality upper cuts for Max-Cut:
        # sum_{j in N(i)} e_ij <= min(di, n - k_min) * y_i + min(di, k_max) * (1 - y_i)
        for i in range(n):
            di = int(graph.degree[i])
            if di == 0:
                continue
            c1 = min(di, max(0, n - k_min))
            c0 = min(di, max(0, k_max))
            if c1 < di or c0 < di:
                # sum e_ij - (c1 - c0) * (z_i + ci_i * x_i) <= c0
                diff = c1 - c0
                for _, eidx in graph.inc[i]:
                    rr.append(r); rc.append(off_e + eidx); rv.append(1.0)
                if diff != 0:
                    rr.append(r); rc.append(i); rv.append(float(-diff * ci[i]))
                lhs.append(-np.inf); rhs.append(float(c0 + diff * z[i])); r += 1

    # (5) L2 exact bilinear McCormick linearization for rho_err(x)
    if has_rho:
        pf = np.asarray(p_err, dtype=float)
        den = float(np.sum(np.sqrt(np.clip(pf[eu] * (1.0 - pf[eu]) * pf[ev] * (1.0 - pf[ev]), 0.0, None))))
        if den > 1e-15:
            # q_idx = x_i * x_j
            for idx in range(m):
                i, j = int(eu[idx]), int(ev[idx])
                qvar = off_q + idx
                # q - x_i <= 0
                rr.extend([r, r]); rc.extend([qvar, i]); rv.extend([1.0, -1.0])
                lhs.append(-np.inf); rhs.append(0.0); r += 1
                # q - x_j <= 0
                rr.extend([r, r]); rc.extend([qvar, j]); rv.extend([1.0, -1.0])
                lhs.append(-np.inf); rhs.append(0.0); r += 1
                # x_i + x_j - q <= 1
                rr.extend([r, r, r]); rc.extend([i, j, qvar]); rv.extend([1.0, 1.0, -1.0])
                lhs.append(-np.inf); rhs.append(1.0); r += 1
            # sum_{(i,j)} (q_ij - p_j x_i - p_i x_j) + sum p_i p_j in [rho_L * den, rho_U * den]
            lin_x = np.zeros(n, dtype=float)
            np.add.at(lin_x, eu, -pf[ev])
            np.add.at(lin_x, ev, -pf[eu])
            const_pp = float(np.sum(pf[eu] * pf[ev]))
            for i in range(n):
                if abs(lin_x[i]) > 1e-15:
                    rr.append(r); rc.append(i); rv.append(lin_x[i])
            for idx in range(m):
                rr.append(r); rc.append(off_q + idx); rv.append(1.0)
            rho_l, rho_u = rho_bounds
            lhs.append((rho_l * den - const_pp) if rho_l is not None else -np.inf)
            rhs.append((rho_u * den - const_pp) if rho_u is not None else np.inf)
            r += 1

    # (6) Violated triangle-cut separation for Max-Cut LP relaxation
    n_tri_cuts = 0
    if sense == "max" and tri_cut_rounds > 0 and m >= 3:
        tris = graph.triangles
        if len(tris) > 0:
            added_tris: set[int] = set()
            for _ in range(tri_cut_rounds):
                A_lp = csc_matrix((rv, (rr, rc)), shape=(r, nvars))
                lhs_arr = np.asarray(lhs, dtype=float)
                rhs_arr = np.asarray(rhs, dtype=float)
                # Separate equalities & inequalities cleanly for linprog
                eq_mask = np.isfinite(lhs_arr) & np.isfinite(rhs_arr) & (np.abs(lhs_arr - rhs_arr) <= 1e-12)
                ub_mask = (~eq_mask) & np.isfinite(rhs_arr)
                lb_mask = (~eq_mask) & np.isfinite(lhs_arr)
                A_eq = A_lp[eq_mask] if eq_mask.any() else None
                b_eq = rhs_arr[eq_mask] if eq_mask.any() else None
                ub_mats, ub_vecs = [], []
                if ub_mask.any():
                    ub_mats.append(A_lp[ub_mask])
                    ub_vecs.append(rhs_arr[ub_mask])
                if lb_mask.any():
                    ub_mats.append(-A_lp[lb_mask])
                    ub_vecs.append(-lhs_arr[lb_mask])
                if ub_mats:
                    from scipy.sparse import vstack
                    A_ub = vstack(ub_mats, format="csc")
                    b_ub = np.concatenate(ub_vecs)
                else:
                    A_ub, b_ub = None, None
                res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
                if not res_lp.success or res_lp.x is None:
                    break
                ev_lp = res_lp.x[off_e : off_e + m]
                viol = ev_lp[tris[:, 0]] + ev_lp[tris[:, 1]] + ev_lp[tris[:, 2]] - 2.0
                bad = np.where(viol > 1e-4)[0]
                if len(bad) == 0:
                    break
                if len(bad) > max_cuts_per_round:
                    bad = bad[np.argpartition(-viol[bad], max_cuts_per_round)[:max_cuts_per_round]]
                new_cnt = 0
                for ti in bad:
                    tii = int(ti)
                    if tii in added_tris:
                        continue
                    added_tris.add(tii)
                    e1, e2, e3 = int(tris[tii, 0]), int(tris[tii, 1]), int(tris[tii, 2])
                    rr.extend([r, r, r])
                    rc.extend([off_e + e1, off_e + e2, off_e + e3])
                    rv.extend([1.0, 1.0, 1.0])
                    lhs.append(-np.inf)
                    rhs.append(2.0)
                    r += 1
                    new_cnt += 1
                    n_tri_cuts += 1
                if new_cnt == 0:
                    break

    A = csc_matrix((rv, (rr, rc)), shape=(r, nvars))
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(np.zeros(nvars), np.ones(nvars)),
        constraints=LinearConstraint(A, np.asarray(lhs, dtype=float), np.asarray(rhs, dtype=float)),
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)},
    )

    if res.status == 2:
        # Infeasible
        return (np.inf, np.inf, None, 2, n_tri_cuts) if sense == "min" else (-np.inf, -np.inf, None, 2, n_tri_cuts)

    witness_y = None
    primal_d = np.inf if sense == "min" else -np.inf
    if res.x is not None:
        x_sol = np.rint(res.x[:n]).astype(np.int8)
        if _check_feasibility(
            graph, z, x_sol, b10, b01, exact_counts, b_total, cell_weights, weight_budget, p_err, rho_bounds, tol=1e-6
        ):
            primal_d, _, witness_y = _eval_D_from_x(graph, z, x_sol)

    # Certified dual bound from HiGHS
    raw_dual = getattr(res, "mip_dual_bound", None)
    if raw_dual is not None and np.isfinite(raw_dual):
        dual_d = (float(raw_dual) + const_offset) if sense == "min" else (-float(raw_dual) + const_offset)
    elif res.status == 0 and res.fun is not None:
        dual_d = (float(res.fun) + const_offset) if sense == "min" else (-float(res.fun) + const_offset)
    else:
        dual_d = -1.0 if sense == "min" else 1.0

    # Ensure sound numerical ordering despite 1e-12 floating-point noise
    if sense == "min" and witness_y is not None:
        dual_d = min(dual_d, primal_d)
    elif sense == "max" and witness_y is not None:
        dual_d = max(dual_d, primal_d)

    return dual_d, primal_d, witness_y, int(res.status), n_tri_cuts


def solve_bounds(
    graph: FieldGraph,
    z: np.ndarray,
    *,
    mode: str = "inverse",
    b_fp: int,
    b_fn: int,
    exact_counts: bool = False,
    b_total: int | None = None,
    cell_weights: np.ndarray | None = None,
    weight_budget: float | None = None,
    p_err: np.ndarray | None = None,
    rho_bounds: tuple[float | None, float | None] | None = None,
    margin: float = 0.0,
    need_tight_bounds: bool = True,
    time_limit: float = 15.0,
    mip_rel_gap: float = 1e-6,
    tol: float = 1e-9,
    seed_offset: int = 0,
) -> BoundsResult:
    """Certified 4-stage partial-identification solver for Forward-Audit and Inverse-Deployment.

    Returns BoundsResult with certified enclosure:
        L_dual <= L^* <= L_primal <= U_primal <= U^* <= U_dual
    and strict 4-way status:
        'certified_mixed' | 'certified_segregated' | 'proved_non_identifiable' | 'computationally_undecided'.
    """
    t0 = time.perf_counter()
    z_int = np.asarray(z, dtype=np.int8)
    b10, b01, idx1, idx0 = _flip_budgets(z_int, mode, b_fp, b_fn)

    # Check trivial count infeasibility
    if exact_counts and (b10 < 0 or b01 < 0 or b10 > len(idx1) or b01 > len(idx0)):
        return BoundsResult(
            L_dual=np.nan, L_primal=np.nan, U_primal=np.nan, U_dual=np.nan,
            status=STATUS_UNDECIDED,
            H_min_dual=np.nan, H_min_primal=np.nan, H_max_primal=np.nan, H_max_dual=np.nan,
            witness_min=None, witness_max=None, stage_decided=1,
            runtime_sec=time.perf_counter() - t0, infeasible=True,
        )

    k0 = int(z_int.sum())
    if exact_counts:
        k_min = k_max = k0 - b10 + b01
    else:
        b10_eff = min(b10, k0)
        b01_eff = min(b01, graph.n - k0)
        if b_total is not None:
            b10_eff = min(b10_eff, b_total)
            b01_eff = min(b01_eff, b_total)
        k_min = max(0, k0 - b10_eff)
        k_max = min(graph.n, k0 + b01_eff)
    fixed_k = (k_min == k_max)
    hm_fixed = float(graph.hmix_table[k_min]) if fixed_k else np.nan

    # Stage 1: Instant analytic outer bound
    L_dual, U_dual, h_lb_a, h_ub_a = _analytic_outer_bounds(graph, z_int, b10, b01, exact_counts, b_total)

    # Trivial zero-flip exact case
    b_cap = (b10 + b01) if exact_counts else min(min(b10, k0) + min(b01, graph.n - k0), b_total if b_total is not None else graph.n)
    if b_cap == 0:
        x0 = np.zeros(graph.n, dtype=np.int8)
        if not _check_feasibility(graph, z_int, x0, b10, b01, exact_counts, b_total, cell_weights, weight_budget, p_err, rho_bounds):
            return BoundsResult(
                L_dual=np.nan, L_primal=np.nan, U_primal=np.nan, U_dual=np.nan,
                status=STATUS_UNDECIDED,
                H_min_dual=np.nan, H_min_primal=np.nan, H_max_primal=np.nan, H_max_dual=np.nan,
                witness_min=None, witness_max=None, stage_decided=1,
                runtime_sec=time.perf_counter() - t0, infeasible=True,
            )
        d0, h0, y0 = _eval_D_from_x(graph, z_int, x0)
        st = _classify_status(d0, d0, d0, d0, margin, tol)
        return BoundsResult(
            L_dual=d0, L_primal=d0, U_primal=d0, U_dual=d0, status=st,
            H_min_dual=h0, H_min_primal=h0, H_max_primal=h0, H_max_dual=h0,
            witness_min=y0, witness_max=y0, stage_decided=1,
            runtime_sec=time.perf_counter() - t0,
        )

    if not need_tight_bounds:
        st1 = _classify_status(L_dual, np.inf, -np.inf, U_dual, margin, tol)
        if st1 in (STATUS_MIXED, STATUS_SEGREGATED):
            return BoundsResult(
                L_dual=L_dual, L_primal=np.nan, U_primal=np.nan, U_dual=U_dual, status=st1,
                H_min_dual=(L_dual + hm_fixed) if fixed_k else h_lb_a,
                H_min_primal=np.nan, H_max_primal=np.nan,
                H_max_dual=(U_dual + hm_fixed) if fixed_k else h_ub_a,
                witness_min=None, witness_max=None, stage_decided=1,
                runtime_sec=time.perf_counter() - t0,
            )

    # Stage 2: Fast constructive primal local search
    L_primal, U_primal, w_min, w_max = _primal_local_search(
        graph, z_int, b10, b01, exact_counts, b_total,
        cell_weights, weight_budget, p_err, rho_bounds,
        n_restarts=8, seed_offset=seed_offset,
    )
    if not need_tight_bounds:
        st2 = _classify_status(L_dual, L_primal, U_primal, U_dual, margin, tol)
        if st2 == STATUS_NON_ID:
            return BoundsResult(
                L_dual=L_dual, L_primal=L_primal, U_primal=U_primal, U_dual=U_dual, status=st2,
                H_min_dual=(L_dual + hm_fixed) if fixed_k else h_lb_a,
                H_min_primal=heterotypic_fraction(graph, w_min) if w_min is not None else np.nan,
                H_max_primal=heterotypic_fraction(graph, w_max) if w_max is not None else np.nan,
                H_max_dual=(U_dual + hm_fixed) if fixed_k else h_ub_a,
                witness_min=w_min, witness_max=w_max, stage_decided=2,
                runtime_sec=time.perf_counter() - t0,
            )

    # Stage 4: Exact HiGHS MILP (skipping unnecessary direction if not need_tight_bounds and already decided)
    milp_st_min = milp_st_max = None
    n_cuts_min = n_cuts_max = 0
    infeasible = False

    run_min = True
    run_max = True
    if not need_tight_bounds:
        # If we already have a primal witness with L_primal <= margin, we don't need to minimize further to decide sign!
        if np.isfinite(L_primal) and L_primal <= margin + tol:
            run_min = False
        if np.isfinite(U_primal) and U_primal >= -margin - tol:
            run_max = False

    if run_min:
        ld, lp, wy, milp_st_min, n_cuts_min = _solve_milp_direction(
            graph, z_int, "min", b10, b01, exact_counts, b_total,
            cell_weights, weight_budget, p_err, rho_bounds,
            time_limit=time_limit, mip_rel_gap=mip_rel_gap,
        )
        if milp_st_min == 2:
            infeasible = True
        else:
            L_dual = max(L_dual, ld)
            if wy is not None and lp < L_primal:
                L_primal = lp
                w_min = wy
            if wy is not None and lp > U_primal:
                U_primal = lp
                w_max = wy

    if (not infeasible) and run_max:
        # Re-check early exit when not need_tight_bounds
        if (not need_tight_bounds) and (L_dual > margin + tol):
            run_max = False
        if run_max:
            ud, up, wy, milp_st_max, n_cuts_max = _solve_milp_direction(
                graph, z_int, "max", b10, b01, exact_counts, b_total,
                cell_weights, weight_budget, p_err, rho_bounds,
                time_limit=time_limit, mip_rel_gap=mip_rel_gap,
            )
            if milp_st_max == 2:
                infeasible = True
            else:
                U_dual = min(U_dual, ud)
                if wy is not None and up > U_primal:
                    U_primal = up
                    w_max = wy
                if wy is not None and up < L_primal:
                    L_primal = up
                    w_min = wy

    if infeasible:
        return BoundsResult(
            L_dual=np.nan, L_primal=np.nan, U_primal=np.nan, U_dual=np.nan,
            status=STATUS_UNDECIDED,
            H_min_dual=np.nan, H_min_primal=np.nan, H_max_primal=np.nan, H_max_dual=np.nan,
            witness_min=None, witness_max=None, stage_decided=4,
            runtime_sec=time.perf_counter() - t0,
            milp_status_min=milp_st_min, milp_status_max=milp_st_max,
            n_cuts_min=n_cuts_min, n_cuts_max=n_cuts_max, infeasible=True,
        )

    # Guarantee sound enclosure ordering
    if np.isfinite(L_primal):
        L_dual = min(L_dual, L_primal)
    if np.isfinite(U_primal):
        U_dual = max(U_dual, U_primal)

    status = _classify_status(L_dual, L_primal, U_primal, U_dual, margin, tol)
    h_min_p = heterotypic_fraction(graph, w_min) if w_min is not None else np.nan
    h_max_p = heterotypic_fraction(graph, w_max) if w_max is not None else np.nan
    return BoundsResult(
        L_dual=L_dual,
        L_primal=L_primal,
        U_primal=U_primal,
        U_dual=U_dual,
        status=status,
        H_min_dual=(L_dual + hm_fixed) if fixed_k else np.nan,
        H_min_primal=h_min_p,
        H_max_primal=h_max_p,
        H_max_dual=(U_dual + hm_fixed) if fixed_k else np.nan,
        witness_min=w_min,
        witness_max=w_max,
        stage_decided=4,
        runtime_sec=time.perf_counter() - t0,
        milp_status_min=milp_st_min,
        milp_status_max=milp_st_max,
        n_cuts_min=n_cuts_min,
        n_cuts_max=n_cuts_max,
    )


def _solve_radius_milp(
    graph: FieldGraph,
    z: np.ndarray,
    direction: str,  # "down" (find H(y) <= theta[k]) or "up" (find H(y) >= theta[k])
    theta: np.ndarray,
    min_b: int = 1,
    max_b: int | None = None,
    time_limit: float = 10.0,
    tol: float = 1e-9,
) -> tuple[int | None, int, bool, np.ndarray | None]:
    """Exact Stage 4 MILP fallback for sign-certification radius: min sum(x_i) s.t. H(y) <=/>= theta[k(y)].

    Returns (rad_ub, rad_lb, certified_exact, witness_y).
    """
    n, m = graph.n, graph.m
    k0 = int(z.sum())
    ci = (1 - 2 * z).astype(float)
    off_e = n
    off_b = n + m
    n_b = n + 1
    nvars = n + m + n_b

    c = np.zeros(nvars, dtype=float)
    c[:n] = 1.0  # minimize Hamming distance sum(x_i)
    integrality = np.zeros(nvars, dtype=np.int8)
    integrality[:n] = 1
    integrality[off_b : off_b + n_b] = 1

    rr: list[int] = []
    rc: list[int] = []
    rv: list[float] = []
    lhs: list[float] = []
    rhs: list[float] = []
    r = 0

    # min_b <= sum x_i <= max_b
    ub_b = float(max_b) if (max_b is not None and max_b >= min_b) else float(n)
    rr.extend([r] * n); rc.extend(range(n)); rv.extend([1.0] * n)
    lhs.append(float(min_b)); rhs.append(ub_b); r += 1

    # sum b_t == 1
    rr.extend([r] * n_b); rc.extend(range(off_b, off_b + n_b)); rv.extend([1.0] * n_b)
    lhs.append(1.0); rhs.append(1.0); r += 1

    # sum ci_i x_i - sum t b_t == -k0
    rr.extend([r] * n); rc.extend(range(n)); rv.extend(ci.tolist())
    rr.extend([r] * n_b); rc.extend(range(off_b, off_b + n_b)); rv.extend([-float(t) for t in range(n_b)])
    lhs.append(float(-k0)); rhs.append(float(-k0)); r += 1

    # Edge linearization (only needed direction!)
    eu, ev = graph.edges_u, graph.edges_v
    if direction == "down":
        # Need e_ij >= |y_i - y_j| since constraint is sum(e_ij)/m - sum(theta_t b_t) <= 0
        for idx in range(m):
            i, j = int(eu[idx]), int(ev[idx])
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([ci[i], -ci[j], -1.0])
            lhs.append(-np.inf); rhs.append(float(z[j] - z[i])); r += 1
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([-ci[i], ci[j], -1.0])
            lhs.append(-np.inf); rhs.append(float(z[i] - z[j])); r += 1
        # Target constraint: (1/m) sum e_idx - sum theta[t] b_t <= tol
        rr.extend([r] * m); rc.extend(range(off_e, off_e + m)); rv.extend([1.0 / m] * m)
        rr.extend([r] * n_b); rc.extend(range(off_b, off_b + n_b)); rv.extend((-theta).tolist())
        lhs.append(-np.inf); rhs.append(float(tol)); r += 1
    else:
        # Need e_ij <= |y_i - y_j| since constraint is sum(e_ij)/m - sum(theta_t b_t) >= 0
        for idx in range(m):
            i, j = int(eu[idx]), int(ev[idx])
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([-ci[i], -ci[j], 1.0])
            lhs.append(-np.inf); rhs.append(float(z[i] + z[j])); r += 1
            rr.extend([r, r, r]); rc.extend([i, j, off_e + idx]); rv.extend([ci[i], ci[j], 1.0])
            lhs.append(-np.inf); rhs.append(float(2 - z[i] - z[j])); r += 1
        # Target constraint: (1/m) sum e_idx - sum theta[t] b_t >= -tol
        rr.extend([r] * m); rc.extend(range(off_e, off_e + m)); rv.extend([1.0 / m] * m)
        rr.extend([r] * n_b); rc.extend(range(off_b, off_b + n_b)); rv.extend((-theta).tolist())
        lhs.append(float(-tol)); rhs.append(np.inf); r += 1
        # Add only top LP-violated triangle cuts (at most 300)
        tris = graph.triangles
        if 0 < len(tris):
            A_lp = csc_matrix((rv, (rr, rc)), shape=(r, nvars))
            lhs_arr = np.asarray(lhs, dtype=float)
            rhs_arr = np.asarray(rhs, dtype=float)
            eq_mask = np.isfinite(lhs_arr) & np.isfinite(rhs_arr) & (np.abs(lhs_arr - rhs_arr) <= 1e-12)
            ub_mask = (~eq_mask) & np.isfinite(rhs_arr)
            lb_mask = (~eq_mask) & np.isfinite(lhs_arr)
            from scipy.sparse import vstack
            ub_mats, ub_vecs = [], []
            if ub_mask.any():
                ub_mats.append(A_lp[ub_mask]); ub_vecs.append(rhs_arr[ub_mask])
            if lb_mask.any():
                ub_mats.append(-A_lp[lb_mask]); ub_vecs.append(-lhs_arr[lb_mask])
            res_lp = linprog(
                c,
                A_ub=vstack(ub_mats, format="csc") if ub_mats else None,
                b_ub=np.concatenate(ub_vecs) if ub_vecs else None,
                A_eq=A_lp[eq_mask] if eq_mask.any() else None,
                b_eq=rhs_arr[eq_mask] if eq_mask.any() else None,
                bounds=(0.0, 1.0),
                method="highs",
            )
            if res_lp.success and res_lp.x is not None:
                ev_lp = res_lp.x[off_e : off_e + m]
                viol = ev_lp[tris[:, 0]] + ev_lp[tris[:, 1]] + ev_lp[tris[:, 2]] - 2.0
                bad = np.where(viol > 1e-4)[0]
                if len(bad) > 300:
                    bad = bad[np.argpartition(-viol[bad], 300)[:300]]
                for ti in bad:
                    e1, e2, e3 = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
                    rr.extend([r, r, r])
                    rc.extend([off_e + e1, off_e + e2, off_e + e3])
                    rv.extend([1.0, 1.0, 1.0])
                    lhs.append(-np.inf); rhs.append(2.0); r += 1

    A = csc_matrix((rv, (rr, rc)), shape=(r, nvars))
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(np.zeros(nvars), np.ones(nvars)),
        constraints=LinearConstraint(A, np.asarray(lhs, dtype=float), np.asarray(rhs, dtype=float)),
        options={"time_limit": float(time_limit), "mip_rel_gap": 1e-6},
    )
    if res.status == 2:
        return None, n + 1, True, None  # Proved unreachable!
    raw_dual = getattr(res, "mip_dual_bound", None)
    dual_lb = int(min_b)
    if raw_dual is not None and np.isfinite(raw_dual):
        dual_lb = max(dual_lb, int(np.ceil(float(raw_dual) - 1e-7)))
    if res.status == 0 and res.x is not None:
        x_sol = np.rint(res.x[:n]).astype(np.int8)
        y_sol = np.bitwise_xor(z, x_sol)
        r_val = int(x_sol.sum())
        return r_val, r_val, True, y_sol
    if res.x is not None:
        x_sol = np.rint(res.x[:n]).astype(np.int8)
        y_sol = np.bitwise_xor(z, x_sol)
        r_val = int(x_sol.sum())
        dual_lb = min(dual_lb, r_val)
        return r_val, dual_lb, (dual_lb == r_val), y_sol
    return None, dual_lb, False, None


def solve_radius(
    graph: FieldGraph,
    z: np.ndarray,
    *,
    target_mode: str = "zero",   # "zero" | "band" | "opposite" | "z_band" | "z_opposite"
    delta: float = 0.05,
    tau: float = 2.0,
    max_bnb_depth: int = 5,
    max_bnb_nodes: int = 80000,
    milp_time_limit: float = 15.0,
    tol: float = 1e-11,
) -> RadiusResult:
    """Exact Stage 3 Branch-and-Bound (+ Stage 4 MILP fallback) for Sign-Certification Radius.

    Target modes:
      - 'zero':       r_*(z; 0), min ||x||_0 s.t. D(y(x)) * D(z) <= 0 (0 if D(z) == 0).
      - 'band':       r_*^band(z; delta), min ||x||_0 s.t. sign(D(z))*D(y) <= delta (0 if |D(z)| <= delta).
      - 'opposite':   r_*^opp(z; delta), min ||x||_0 s.t. sign(D(z))*D(y) <= -delta (0 if D(z) == 0).
      - 'z_band':     r_*^Z(z; tau), min ||x||_0 s.t. sign(Z(z))*Z(y) <= tau (0 if |Z(z)| <= tau).
      - 'z_opposite': min ||x||_0 s.t. sign(Z(z))*Z(y) <= -tau (0 if Z(z) == 0).
    """
    t0 = time.perf_counter()
    z_int = np.asarray(z, dtype=np.int8)
    st0 = mixing_stats(graph, z_int)
    d0 = float(st0["D"])
    z0 = float(st0["Z"])

    # Determine direction and threshold table theta[k] such that goal is H(y) <= theta[k] ("down") or >= theta[k] ("up")
    hm = graph.hmix_table
    sig = graph.sigma_table
    if target_mode == "zero":
        if abs(d0) <= tol:
            return RadiusResult(0, True, "trivial", z_int.copy(), d0, z0, time.perf_counter() - t0, 0, 0)
        direction = "down" if d0 > 0 else "up"
        theta = hm.copy()
    elif target_mode == "band":
        if abs(d0) <= delta + tol:
            return RadiusResult(0, True, "trivial", z_int.copy(), d0, z0, time.perf_counter() - t0, 0, 0)
        direction = "down" if d0 > 0 else "up"
        theta = (hm + delta) if direction == "down" else (hm - delta)
    elif target_mode == "opposite":
        if abs(d0) <= tol:
            return RadiusResult(0, True, "trivial_zero", z_int.copy(), d0, z0, time.perf_counter() - t0, 0, 0)
        direction = "down" if d0 > 0 else "up"
        theta = (hm - delta) if direction == "down" else (hm + delta)
    elif target_mode == "z_band":
        if abs(z0) <= tau + tol:
            return RadiusResult(0, True, "trivial", z_int.copy(), d0, z0, time.perf_counter() - t0, 0, 0)
        direction = "down" if z0 > 0 else "up"
        theta = (hm + tau * sig) if direction == "down" else (hm - tau * sig)
    elif target_mode == "z_opposite":
        if abs(z0) <= tol:
            return RadiusResult(0, True, "trivial_zero", z_int.copy(), d0, z0, time.perf_counter() - t0, 0, 0)
        direction = "down" if z0 > 0 else "up"
        theta = (hm - tau * sig) if direction == "down" else (hm + tau * sig)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode!r}")

    n, m = graph.n, graph.m
    s_edge, g, d_pos, d_neg = _edge_gain_arrays(graph, z_int)
    h0_edges = int(np.sum(z_int[graph.edges_u] != z_int[graph.edges_v]))
    k0 = int(z_int.sum())
    is_down = (direction == "down")
    theta_m = theta * float(m)  # edge-count threshold

    # Order vertices most promising first for Branch-and-Bound
    if is_down:
        # Prefer smallest (most negative) g_i - m * (theta[k0 + ci] - theta[k0])
        delta_score = np.array(
            [g[i] - (theta_m[k0 + (1 - 2 * int(z_int[i]))] - theta_m[k0]) for i in range(n)], dtype=float
        )
        order = np.argsort(delta_score, kind="mergesort")
    else:
        delta_score = np.array(
            [g[i] - (theta_m[k0 + (1 - 2 * int(z_int[i]))] - theta_m[k0]) for i in range(n)], dtype=float
        )
        order = np.argsort(-delta_score, kind="mergesort")

    # Relabel structures into search order for O(1) slice access
    inv_order = np.empty(n, dtype=np.int32)
    inv_order[order] = np.arange(n, dtype=np.int32)
    z_ord = z_int[order]
    g_ord = g[order].astype(np.int32)
    # Precompute forward-only adjacency lists (neighbors with higher index in search order)
    fwd_nb: list[np.ndarray] = []
    fwd_s: list[np.ndarray] = []
    # Also precompute suffix counts of z==1 and z==0 for instant [k_lo, k_hi] bounds
    suf_ones = np.zeros(n + 1, dtype=np.int32)
    suf_zeros = np.zeros(n + 1, dtype=np.int32)
    for pos in range(n - 1, -1, -1):
        suf_ones[pos] = suf_ones[pos + 1] + (1 if z_ord[pos] == 1 else 0)
        suf_zeros[pos] = suf_zeros[pos + 1] + (1 if z_ord[pos] == 0 else 0)

    # Suffix degree bounds inside C = [pos..n-1]
    # Note: d_pos_ord[i] >= d_pos(i in C), valid and O(1)! Even better, compute exact d_pos_fwd / d_neg_fwd?
    # Wait: inside C = [pos..n-1], a vertex j >= pos can have edges to vertices both before and after j inside C!
    # So total degree in G (d_pos_ord[j], d_neg_ord[j]) is an O(1) sound upper bound on degree inside C.
    d_pos_ord = d_pos[order].astype(np.int32)
    d_neg_ord = d_neg[order].astype(np.int32)

    for pos in range(n):
        orig_u = int(order[pos])
        nbs = []
        ss = []
        for orig_v, eidx in graph.inc[orig_u]:
            p_v = int(inv_order[orig_v])
            if p_v > pos:
                nbs.append(p_v)
                ss.append(int(s_edge[eidx]))
        fwd_nb.append(np.asarray(nbs, dtype=np.int32))
        fwd_s.append(np.asarray(ss, dtype=np.int32))

    # Precompute vectorized k-step array for O(1) leaf check
    k_step_ord = np.where(z_ord == 1, -1, 1).astype(np.int32)
    tol_m = tol * float(m)

    # Iterative deepening Branch-and-Bound for B = 1 .. min(max_bnb_depth, n)
    nodes = 0
    budget_hit = False
    found_subset: list[int] | None = None
    delta_vec = g_ord.copy()
    chosen: list[int] = []

    def dfs(start: int, rem: int, cur_e: int, cur_k: int) -> bool:
        nonlocal nodes, budget_hit, found_subset
        if rem == 1:
            # Vectorized exact O(n - start) leaf check
            nodes += 1
            nks = cur_k + k_step_ord[start:]
            nes = cur_e + delta_vec[start:]
            if is_down:
                hits = np.flatnonzero(nes <= theta_m[nks] + tol_m)
            else:
                hits = np.flatnonzero(nes >= theta_m[nks] - tol_m)
            if len(hits):
                found_subset = chosen + [start + int(hits[0])]
                return True
            return False

        if n - start < rem:
            return False
        nodes += 1
        if nodes > max_bnb_nodes:
            budget_hit = True
            return False

        # Compute sound bound over all T subseteq [start..n-1], |T| == rem
        max_drop = min(rem, int(suf_ones[start]))
        max_add = min(rem, int(suf_zeros[start]))
        # k_final = cur_k - q1 + (rem - q1) = cur_k + rem - 2*q1
        # q1 in [rem - max_add, max_drop]
        q1_lo = rem - max_add
        q1_hi = max_drop
        k_lo = cur_k + rem - 2 * q1_hi
        k_hi = cur_k + rem - 2 * q1_lo

        if is_down:
            max_th = float(theta_m[k_lo : k_hi + 1].max())
            # Lower bound on edge count: cur_e + sum of rem smallest (delta_vec[p] - min(rem - 1, d_pos_ord[p]))
            terms = delta_vec[start:] - np.minimum(rem - 1, d_pos_ord[start:])
            if len(terms) > rem:
                lb_add = int(np.partition(terms, rem - 1)[:rem].sum())
            else:
                lb_add = int(terms.sum())
            if cur_e + lb_add > max_th + tol * m:
                return False
        else:
            min_th = float(theta_m[k_lo : k_hi + 1].min())
            terms = delta_vec[start:] + np.minimum(rem - 1, d_neg_ord[start:])
            if len(terms) > rem:
                ub_add = int(np.partition(terms, len(terms) - rem)[-rem:].sum())
            else:
                ub_add = int(terms.sum())
            if cur_e + ub_add < min_th - tol * m:
                return False

        # Branch on next vertex p in [start .. n - rem]
        for p in range(start, n - rem + 1):
            ne = cur_e + int(delta_vec[p])
            nk = cur_k - 1 if z_ord[p] == 1 else cur_k + 1
            nbs = fwd_nb[p]
            ss = fwd_s[p]
            if len(nbs):
                delta_vec[nbs] -= 2 * ss
            chosen.append(p)
            ok = dfs(p + 1, rem - 1, ne, nk)
            chosen.pop()
            if len(nbs):
                delta_vec[nbs] += 2 * ss
            if ok:
                return True
            if budget_hit:
                return False
        return False

    depth_limit = min(max_bnb_depth, n)
    proved_up_to = 0
    for B in range(1, depth_limit + 1):
        budget_hit = False
        found_subset = None
        if dfs(0, B, h0_edges, k0):
            assert found_subset is not None and len(found_subset) == B
            x_sol = np.zeros(n, dtype=np.int8)
            x_sol[order[found_subset]] = 1
            y_sol = np.bitwise_xor(z_int, x_sol)
            st_w = mixing_stats(graph, y_sol)
            return RadiusResult(
                radius=B,
                certified_exact=True,
                method="bnb",
                witness_y=y_sol,
                witness_D=float(st_w["D"]),
                witness_Z=float(st_w["Z"]),
                runtime_sec=time.perf_counter() - t0,
                nodes_visited=nodes,
                radius_lb=B,
            )
        if budget_hit:
            break
        proved_up_to = B

    if proved_up_to == n:
        return RadiusResult(None, True, "unreachable", None, np.nan, np.nan, time.perf_counter() - t0, nodes, n + 1)

    # Quick greedy upper bound on flips needed before calling Stage 4 MILP
    greedy_ub: int | None = None
    greedy_y: np.ndarray | None = None
    gx = np.zeros(n, dtype=np.int8)
    ga = g.astype(np.int32).copy()
    ge = h0_edges
    gk = k0
    nb_s = [
        (np.asarray([j for j, _ in graph.inc[i]], dtype=np.int32),
         np.asarray([int(s_edge[eidx]) for _, eidx in graph.inc[i]], dtype=np.int32))
        for i in range(n)
    ]
    k_step = np.where(z_int == 1, -1, 1).astype(np.int32)
    for step in range(1, n + 1):
        avail = np.flatnonzero(gx == 0)
        if not len(avail):
            break
        nks = gk + k_step[avail]
        nes = ge + ga[avail]
        margin_v = (nes - theta_m[nks]) if is_down else (theta_m[nks] - nes)
        best_pos = int(np.argmin(margin_v))
        bv = int(avail[best_pos])
        gx[bv] = 1
        ge = int(nes[best_pos])
        gk = int(nks[best_pos])
        nbs_b, ss_b = nb_s[bv]
        if len(nbs_b):
            ga[nbs_b] -= 2 * ss_b
        if margin_v[best_pos] <= tol_m:
            greedy_ub = step
            greedy_y = np.bitwise_xor(z_int, gx)
            break

    # If greedy already hits proved_up_to + 1, we just PROVED exact optimality without MILP!
    if greedy_ub is not None and greedy_ub == proved_up_to + 1:
        st_w = mixing_stats(graph, greedy_y)
        return RadiusResult(
            radius=greedy_ub,
            certified_exact=True,
            method="bnb",
            witness_y=greedy_y,
            witness_D=float(st_w["D"]),
            witness_Z=float(st_w["Z"]),
            runtime_sec=time.perf_counter() - t0,
            nodes_visited=nodes,
            radius_lb=greedy_ub,
        )

    # Stage 4: Exact HiGHS MILP fallback starting from min_b = proved_up_to + 1
    rad_m, rad_lb_m, exact_m, y_m = _solve_radius_milp(
        graph, z_int, direction, theta, min_b=proved_up_to + 1, max_b=greedy_ub, time_limit=milp_time_limit
    )
    if rad_m is None and exact_m:
        return RadiusResult(None, True, "unreachable", None, np.nan, np.nan, time.perf_counter() - t0, nodes, n + 1)

    best_ub = rad_m if rad_m is not None else greedy_ub
    best_y = y_m if y_m is not None else greedy_y
    best_lb = max(proved_up_to + 1, rad_lb_m)
    if best_ub is not None:
        best_lb = min(best_lb, best_ub)
        if best_lb == best_ub:
            exact_m = True

    if exact_m and best_y is not None:
        st_w = mixing_stats(graph, best_y)
        return RadiusResult(
            radius=best_ub,
            certified_exact=True,
            method="milp",
            witness_y=best_y,
            witness_D=float(st_w["D"]),
            witness_Z=float(st_w["Z"]),
            runtime_sec=time.perf_counter() - t0,
            nodes_visited=nodes,
            radius_lb=int(best_ub),
        )

    # Stage 4b: Tight fixed-b_total binary search via solve_bounds (exploits tight k-window + deg-card + tri cuts)
    if (not exact_m) and target_mode in ("zero", "band") and (best_ub is not None) and (best_lb < best_ub):
        thr = 0.0 if target_mode == "zero" else float(delta)
        lo, hi = int(best_lb), int(best_ub)
        bs_tol = 1e-9
        while lo < hi:
            mid = (lo + hi) // 2
            b_res = solve_bounds(
                graph, z_int, mode="inverse", b_fp=mid, b_fn=mid, b_total=mid,
                exact_counts=False, margin=thr, need_tight_bounds=False,
                time_limit=max(4.0, min(milp_time_limit, 12.0)),
            )
            if is_down:
                if b_res.L_dual > thr + bs_tol:
                    lo = mid + 1
                elif np.isfinite(b_res.L_primal) and b_res.L_primal <= thr + bs_tol and b_res.witness_min is not None:
                    w_ham = int(np.bitwise_xor(z_int, b_res.witness_min).sum())
                    if w_ham < hi:
                        hi = w_ham
                        best_y = b_res.witness_min
                    else:
                        hi = mid
                        best_y = b_res.witness_min
                else:
                    break
            else:
                if b_res.U_dual < -thr - bs_tol:
                    lo = mid + 1
                elif np.isfinite(b_res.U_primal) and b_res.U_primal >= -thr - bs_tol and b_res.witness_max is not None:
                    w_ham = int(np.bitwise_xor(z_int, b_res.witness_max).sum())
                    if w_ham < hi:
                        hi = w_ham
                        best_y = b_res.witness_max
                    else:
                        hi = mid
                        best_y = b_res.witness_max
                else:
                    break
        best_lb, best_ub = lo, hi
        if best_lb == best_ub and best_y is not None:
            st_w = mixing_stats(graph, best_y)
            return RadiusResult(
                radius=best_ub,
                certified_exact=True,
                method="bsearch",
                witness_y=best_y,
                witness_D=float(st_w["D"]),
                witness_Z=float(st_w["Z"]),
                runtime_sec=time.perf_counter() - t0,
                nodes_visited=nodes,
                radius_lb=best_lb,
            )

    if best_y is not None:
        st_w = mixing_stats(graph, best_y)
        return RadiusResult(
            radius=best_ub,
            certified_exact=False,
            method="undecided",
            witness_y=best_y,
            witness_D=float(st_w["D"]),
            witness_Z=float(st_w["Z"]),
            runtime_sec=time.perf_counter() - t0,
            nodes_visited=nodes,
            radius_lb=best_lb,
        )
    return RadiusResult(None, False, "undecided", None, np.nan, np.nan, time.perf_counter() - t0, nodes, best_lb)


# ---------------------------------------------------------------------------
# Exhaustive Brute-Force Verification Suite (for n <= 14)
# ---------------------------------------------------------------------------

def brute_force_all_states(graph: FieldGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all 2^n binary states for small n <= 14, returning (Y, H, D, Z)."""
    n = graph.n
    assert n <= 14, f"Brute force requires n <= 14, got {n}"
    ints = np.arange(1 << n, dtype=np.uint32)
    bits = ((ints[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.int8)
    het = (bits[:, graph.edges_u] != bits[:, graph.edges_v]).mean(axis=1)
    ks = bits.sum(axis=1)
    d = het - graph.hmix_table[ks]
    sig = graph.sigma_table[ks]
    z = np.where(sig > 1e-12, d / np.where(sig > 1e-12, sig, 1.0), 0.0)
    return bits, het, d, z


def run_brute_force_checks(graphs: list[FieldGraph], max_n: int = 14) -> pd.DataFrame:
    """Exhaustively verify sigma_mix^2, forward/inverse L0/L1/L2 bounds, and all 4 radii on all n <= max_n fields."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    small = [g for g in graphs if g.n <= max_n]
    rows = []
    for g in small:
        bits, het, d_all, z_all = brute_force_all_states(g)
        y_true = g.y_true
        k_true = int(y_true.sum())
        y_hat = ranked_labels(g.scores["vm_CD3"], k_true, g.ties)
        fp = int(((y_hat == 1) & (y_true == 0)).sum())
        fn = int(((y_hat == 0) & (y_true == 1)).sum())

        # 1. Verify exact hypergeometric null variance against full permutation enumeration for k = k_true
        mask_k = (bits.sum(axis=1) == k_true)
        var_bf = float(np.var(het[mask_k], ddof=0))
        var_cf = hypergeom_null_var(g.n, g.m, g.degree, k_true)
        var_err = abs(var_bf - var_cf)
        assert var_err < 1e-11, f"Variance mismatch in {g.study}/{g.field}: bf={var_bf}, cf={var_cf}"

        # 2. Verify Forward-Audit exact (FP, FN) bounds
        x_fwd = np.bitwise_xor(bits, y_true[None, :])
        f_fp = x_fwd[:, y_true == 0].sum(axis=1)
        f_fn = x_fwd[:, y_true == 1].sum(axis=1)
        m_fwd = (f_fp == fp) & (f_fn == fn)
        bf_fwd_min, bf_fwd_max = float(d_all[m_fwd].min()), float(d_all[m_fwd].max())
        res_fwd = solve_bounds(g, y_true, mode="forward", b_fp=fp, b_fn=fn, exact_counts=True, need_tight_bounds=True)
        fwd_err = max(abs(res_fwd.L_dual - bf_fwd_min), abs(res_fwd.L_primal - bf_fwd_min),
                      abs(res_fwd.U_primal - bf_fwd_max), abs(res_fwd.U_dual - bf_fwd_max))
        assert fwd_err < 1e-9, f"Forward mismatch {g.field}: err={fwd_err}"

        # 3. Verify Inverse exact (FP, FN) bounds
        x_inv = np.bitwise_xor(bits, y_hat[None, :])
        i_fp = x_inv[:, y_hat == 1].sum(axis=1)
        i_fn = x_inv[:, y_hat == 0].sum(axis=1)
        m_inv = (i_fp == fp) & (i_fn == fn)
        bf_inv_min, bf_inv_max = float(d_all[m_inv].min()), float(d_all[m_inv].max())
        res_inv = solve_bounds(g, y_hat, mode="inverse", b_fp=fp, b_fn=fn, exact_counts=True, need_tight_bounds=True)
        inv_err = max(abs(res_inv.L_dual - bf_inv_min), abs(res_inv.L_primal - bf_inv_min),
                      abs(res_inv.U_primal - bf_inv_max), abs(res_inv.U_dual - bf_inv_max))
        assert inv_err < 1e-9, f"Inverse exact mismatch {g.field}: err={inv_err}"

        # 4. Verify Inverse inequality (L0 variable-k one-hot b_t) + L1 + L2 bounds on n <= 12
        l0_err = l1_err = l2_err = 0.0
        if g.n <= 12:
            b_fp_ineq = max(1, min(fp, 2))
            b_fn_ineq = max(1, min(fn, 2))
            m_l0 = (i_fp <= b_fp_ineq) & (i_fn <= b_fn_ineq)
            bf_l0_min, bf_l0_max = float(d_all[m_l0].min()), float(d_all[m_l0].max())
            res_l0 = solve_bounds(g, y_hat, mode="inverse", b_fp=b_fp_ineq, b_fn=b_fn_ineq, exact_counts=False, need_tight_bounds=True)
            l0_err = max(abs(res_l0.L_dual - bf_l0_min), abs(res_l0.U_dual - bf_l0_max))
            assert l0_err < 1e-9, f"Inverse L0 mismatch {g.field}: err={l0_err}"

            # L1 with deterministic cell weights
            rng = np.random.default_rng(seed(("l1test", g.field)))
            p_err = np.clip(rng.uniform(0.08, 0.45, size=g.n), 0.05, 0.95)
            w = -np.log(p_err)
            # Choose budget guaranteed feasible for x_true_err or moderate flips
            w_vals = x_inv @ w
            w_bud = float(np.quantile(w_vals[m_l0], 0.5))
            m_l1 = m_l0 & (w_vals <= w_bud + 1e-9)
            bf_l1_min, bf_l1_max = float(d_all[m_l1].min()), float(d_all[m_l1].max())
            res_l1 = solve_bounds(
                g, y_hat, mode="inverse", b_fp=b_fp_ineq, b_fn=b_fn_ineq, exact_counts=False,
                cell_weights=w, weight_budget=w_bud, need_tight_bounds=True,
            )
            l1_err = max(abs(res_l1.L_dual - bf_l1_min), abs(res_l1.U_dual - bf_l1_max))
            assert l1_err < 1e-8, f"Inverse L1 mismatch {g.field}: err={l1_err}"

            # L2 with dyadic error correlation rho_err(x) in [rho_L, rho_U]
            u, v = g.edges_u, g.edges_v
            den = float(np.sum(np.sqrt(p_err[u] * (1.0 - p_err[u]) * p_err[v] * (1.0 - p_err[v]))))
            rho_all = np.sum((x_inv[:, u] - p_err[u]) * (x_inv[:, v] - p_err[v]), axis=1) / den
            rho_l = float(np.quantile(rho_all[m_l1], 0.25))
            rho_u = float(np.quantile(rho_all[m_l1], 0.75))
            m_l2 = m_l1 & (rho_all >= rho_l - 1e-9) & (rho_all <= rho_u + 1e-9)
            if m_l2.any():
                bf_l2_min, bf_l2_max = float(d_all[m_l2].min()), float(d_all[m_l2].max())
                res_l2 = solve_bounds(
                    g, y_hat, mode="inverse", b_fp=b_fp_ineq, b_fn=b_fn_ineq, exact_counts=False,
                    cell_weights=w, weight_budget=w_bud, p_err=p_err, rho_bounds=(rho_l, rho_u),
                    need_tight_bounds=True,
                )
                l2_err = max(abs(res_l2.L_dual - bf_l2_min), abs(res_l2.U_dual - bf_l2_max))
                assert l2_err < 1e-7, f"Inverse L2 mismatch {g.field}: err={l2_err} (bf={bf_l2_min:.6f},{bf_l2_max:.6f} vs milp={res_l2.L_dual:.6f},{res_l2.U_dual:.6f})"

        # 5. Verify ALL 4 radii against brute force on y_hat
        ham = x_inv.sum(axis=1)
        st_hat = mixing_stats(g, y_hat)
        d0, z0 = float(st_hat["D"]), float(st_hat["Z"])

        def bf_rad(cond: np.ndarray) -> int | None:
            return int(ham[cond].min()) if cond.any() else None

        bf_r0 = 0 if abs(d0) <= 1e-11 else bf_rad((d_all <= 1e-11) if d0 > 0 else (d_all >= -1e-11))
        bf_rb = 0 if abs(d0) <= 0.05 + 1e-11 else bf_rad((d_all <= 0.05 + 1e-11) if d0 > 0 else (d_all >= -0.05 - 1e-11))
        bf_ro = 0 if abs(d0) <= 1e-11 else bf_rad((d_all <= -0.05 + 1e-11) if d0 > 0 else (d_all >= 0.05 - 1e-11))
        bf_rz = 0 if abs(z0) <= 2.0 + 1e-11 else bf_rad((z_all <= 2.0 + 1e-11) if z0 > 0 else (z_all >= -2.0 - 1e-11))

        r0 = solve_radius(g, y_hat, target_mode="zero")
        rb = solve_radius(g, y_hat, target_mode="band", delta=0.05)
        ro = solve_radius(g, y_hat, target_mode="opposite", delta=0.05)
        rz = solve_radius(g, y_hat, target_mode="z_band", tau=2.0)

        assert r0.certified_exact and r0.radius == bf_r0, f"r0 mismatch {g.field}: {r0.radius} vs {bf_r0}"
        assert rb.certified_exact and rb.radius == bf_rb, f"rb mismatch {g.field}: {rb.radius} vs {bf_rb}"
        assert ro.certified_exact and ro.radius == bf_ro, f"ro mismatch {g.field}: {ro.radius} vs {bf_ro}"
        assert rz.certified_exact and rz.radius == bf_rz, f"rz mismatch {g.field}: {rz.radius} vs {bf_rz}"

        rows.append(
            {
                "study": g.study,
                "field": g.field,
                "n": g.n,
                "m": g.m,
                "fp": fp,
                "fn": fn,
                "var_err": var_err,
                "fwd_err": fwd_err,
                "inv_err": inv_err,
                "l0_err": l0_err,
                "l1_err": l1_err,
                "l2_err": l2_err,
                "r0": r0.radius,
                "r_band05": rb.radius,
                "r_opp05": -1 if ro.radius is None else ro.radius,
                "r_z2": rz.radius,
                "all_exact": True,
            }
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS / "m1_solver_checks.csv", index=False)
    return df_out


def main() -> None:
    t0 = time.perf_counter()
    graphs = load_fields(verify_against_r38=True)
    print(f"Loaded {len(graphs)} fields ({sum(g.n for g in graphs)} cells, {sum(g.m for g in graphs)} edges) in {time.perf_counter()-t0:.2f}s", flush=True)
    t1 = time.perf_counter()
    checks = run_brute_force_checks(graphs, max_n=14)
    print(
        f"Brute-force verification PASSED on {len(checks)} fields (n<=14; L0/L1/L2 on {(checks.n<=12).sum()} fields n<=12) "
        f"in {time.perf_counter()-t1:.2f}s | max_err: var={checks.var_err.max():.2e}, fwd={checks.fwd_err.max():.2e}, "
        f"inv={checks.inv_err.max():.2e}, L0={checks.l0_err.max():.2e}, L1={checks.l1_err.max():.2e}, L2={checks.l2_err.max():.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()

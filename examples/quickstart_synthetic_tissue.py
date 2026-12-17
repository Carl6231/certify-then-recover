"""Two-stage inference for a fixed synthetic population. No data files required."""
import numpy as np

from certify_then_recover import E_eb_opt, tight_graph_support
from certify_then_recover import identification as m1
from certify_then_recover import joint_pipeline as m10
from certify_then_recover import recover_gppi as m7


def field():
    """An eight-cell grid with 15 µm spacing and an 8–20 µm edge rule."""
    xy = 15.0 * np.array([(x, y) for y in range(2) for x in range(4)])
    u, v, distance = m1.build_edges(xy)
    n = len(xy)
    inc = [[] for _ in range(n)]
    for e, (i, j) in enumerate(zip(u, v)):
        inc[i].append((j, e))
        inc[j].append((i, e))
    # The central 2 x 2 block is misclassified. Both maps contain four T cells.
    truth = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=np.int8)
    proxy = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    graph = m1.FieldGraph(
        study="synthetic", patient="1", core="1", field="1", site="grid",
        fine=False, phase=False, n=n, m=len(u), xy=xy, edges_u=u, edges_v=v,
        edge_dist=distance, degree=np.bincount(np.r_[u, v], minlength=n),
        adj=[np.array([j for j, _ in row], dtype=np.int32) for row in inc], inc=inc,
        y_true=truth, ties=np.arange(n, dtype=np.uint64), scores={}, cid=np.arange(n),
    )
    return graph, proxy


def main():
    g, z = field()
    fp = np.count_nonzero(z > g.y_true)
    fn = np.count_nonzero(z < g.y_true)
    assert fp == fn == 2

    # Two map pairs on the same grid. Both have two FP and two FN by construction.
    # These exact error counts are an oracle input, unavailable for a new stain.
    maps = [(z, g.y_true), (np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=np.int8),
                            np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8))]
    boxes, proxy, truth = [], [], []
    for predicted, reference in maps:
        assert np.count_nonzero(predicted > reference) == fp
        assert np.count_nonzero(predicted < reference) == fn
        fit = m1.solve_bounds(g, predicted, b_fp=fp, b_fn=fn, exact_counts=True)
        assert np.allclose([fit.L_dual, fit.U_dual], [fit.L_primal, fit.U_primal], atol=1e-10, rtol=0)
        boxes.append([fit.L_dual, fit.U_dual])
        proxy.append(m1.mixing_stats(g, predicted)["D"])
        truth.append(m1.mixing_stats(g, reference)["D"])
    radius = m1.solve_radius(g, z, target_mode="zero")
    assert radius.certified_exact and truth[0] > 0 > proxy[0]

    # Route A tests the mean over 400 equal-sized units, one ROI per unit.
    # Reserve alpha1 even though the error counts in this example are known.
    alpha1, alpha2 = m10.SPLITS[1]
    kind = np.tile([0, 1, 1, 1], 100)
    n = len(kind)
    cells = np.full(n, g.n)
    locked, _, f = m10.route_plan("A", np.array(boxes)[kind], cells, .2)
    assert not locked.any()

    # Sample each whole ROI independently. Only earlier verified units train beta.
    a = np.full(n, 1 / n)
    x = np.array(proxy)[kind]
    p = m7.probabilities(a, cells, np.zeros(n), f)
    bounds = np.tile(tight_graph_support(g), (n, 1))
    rng = np.random.default_rng(2026)
    starts, order = np.arange(n), rng.permutation(n)
    keep = rng.random(n) < p
    observed = np.where(keep, np.array(truth)[kind], np.nan)
    beta = m7.roi_beta(observed, x, a, p, keep[None], starts, order[None])
    estimate, _ = m7.roi_estimate(observed, a, p, keep[None], beta * x)
    lo, hi = E_eb_opt(observed, a, p, bounds, keep, x, starts, order, alpha=alpha2)
    interval = f"[{lo:+.4f}, {hi:+.4f}]" if lo <= hi else "empty set"

    print("Synthetic tissue                    Result")
    print("-" * 61)
    print(f"Example ROI, T cells                {z.sum()}/{g.n} in both maps, FP = FN = {fp}")
    print(f"Reference D / predicted D           {truth[0]:+.4f} / {proxy[0]:+.4f}")
    print(f"Stage 1, exact [L, U]               [{boxes[0][0]:+.4f}, {boxes[0][1]:+.4f}]")
    print(f"Exact flip radius r_*(0)            {radius.radius} cells")
    print(f"Route A, alpha1 + alpha2            {alpha1:.2f} + {alpha2:.2f} = {alpha1+alpha2:.2f}, fall back")
    print(f"Stage 2, whole ROIs (r=1)           {keep.sum()}/{n} verified, {f:.0%} expected")
    print(f"Graph-PPI / true population mean    {estimate[0]:+.4f} / {np.mean(np.array(truth)[kind]):+.4f}")
    print(f"E_eb_opt, exact R(s), {1-alpha2:.0%} CI        {interval}")


if __name__ == "__main__":
    main()

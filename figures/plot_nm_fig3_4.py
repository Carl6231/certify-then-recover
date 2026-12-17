"""Main Figures 3 and 4. Render the existing M4, M5 and M8 results without rerunning solvers."""
from __future__ import annotations

from math import comb
import warnings


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from certify_then_recover import corollary as cor
from certify_then_recover import downstream_contrasts as m8
from certify_then_recover import identification as ident
import main_fig_style as ms
from certify_then_recover import multigraph_msight as m5
from main_fig_style import COHORT_PAL, PAL
from certify_then_recover.stats_utils import RESULTS, R38_RESULTS, patient_aggregate


def _compute_patient_rho_err() -> pd.DataFrame:
    """Compute exact patient-level core-nested signed rho_err matching m4_spatial_error_corr.csv."""
    rows: list[dict] = []
    for st in ("Orion", "Schurch", "Haist"):
        df = pd.read_csv(R38_RESULTS / f"{st}_cells.csv.gz", float_precision="round_trip")
        for _, g in df.groupby("field", sort=False):
            y = g["labelT"].to_numpy(dtype=bool)
            ties = g["ties"].to_numpy(dtype=np.uint64)
            for m in ("vm_CD3", "vm_CD45", "projected_T", "morph_center", "actual_T"):
                rows.append(cor._field_spatial_error_stats(g, g[m].to_numpy(float), m))
            s3 = g["vm_CD3"].to_numpy(float)
            s45 = g["vm_CD45"].to_numpy(float)
            src = cor.within_class_reassign(s3, s45, y, ties)
            gcf = g.copy()
            gcf["ties"] = ties[src]
            rows.append(cor._field_spatial_error_stats(gcf, s3[src], "vm_CD3_by_vm_CD45_rank"))
    return patient_aggregate(pd.DataFrame(rows), ["rho_err_signed"], group_cols=("study", "model"))


def _msight_t_contact_indicators(g: ident.FieldGraph, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Compute per-T-cell contact hub indicator c_i(y), F_{T->B}, and null-centered Delta_{T->B}."""
    n = g.n
    y_int = np.asarray(y, dtype=np.int8)
    k = int(y_int.sum())
    has_b_nb = np.zeros(n, dtype=bool)
    for u, v in zip(g.edges_u, g.edges_v):
        ui, vi = int(u), int(v)
        if y_int[ui] == 1 and y_int[vi] == 0:
            has_b_nb[ui] = True
        elif y_int[vi] == 1 and y_int[ui] == 0:
            has_b_nb[vi] = True
    c_ind = ((y_int == 1) & has_b_nb).astype(np.int8)
    f_val = float(c_ind.sum()) / max(1, k)
    mu = float(np.mean([
        1.0 - (comb(k - 1, int(d)) / comb(n - 1, int(d)) if int(d) <= k - 1 else 0.0)
        for d in g.degree
    ])) if 1 <= k <= n - 1 else 0.0
    return c_ind, f_val, f_val - mu


OUT = RESULTS / "nature_figures"
SIZE = (12.4, 13.6)
W, H = (72 * a for a in SIZE)
LEFT, RIGHT = 16.4, W - 16.4
INK, GREY, MIST, LINE, PALE = (PAL[k] for k in ("INK", "SLATE", "MIST", "HAIRLINE", "BG_TINT"))
BLUE, TEAL, RED, GOLD, JADE, INDIGO = (PAL[k] for k in
                                     ("CERULEAN", "TEAL", "CORAL", "MARIGOLD", "JADE", "INDIGO"))
WHITE = "#FFFFFF"
COHORTS = ("Haist", "Schurch", "Orion")
NAMES = dict(zip(COHORTS, ("Haist", "Schürch", "Orion")))
SYMBOLS = dict(zip(COHORTS, ("o", "^", "s")))
METHODS = ("single", "adjacent", "spread")
FLIP, MISS = "edge_flip", "persist_TB_miss_all12"
RANK = "vm_CD3_by_vm_CD45_rank"
PH = r"$P_{\mathrm{H}}$"
RHO = r"$\rho_{\mathrm{err}}$"
FTB = r"$F_{\mathrm{T}\to\mathrm{B}}$"
ANN, CLIN = m5.ANNULUS, m5.CLINICAL
SITES = ("LN_benign", "LN_met_adjacent", "LN_met", "PT")
HAIST = ("PT_vs_LN_benign", "LN_met_vs_LN_benign", "PT+LN_met_vs_LN_benign+LN_met_adjacent")
CRC = "Schurch_front_vs_Orion_bulk"
ENDPOINTS = [(ANN, "D"), (CLIN, "D"), (CLIN, "mSIGHT_Delta_T_to_B")]


def read(name, **options):
    return pd.read_csv(RESULTS / name, float_precision="round_trip", **options)


def signed(v, digits=2):
    return f"{v:+.{digits}f}".replace("-", "−")


def page():
    ms.set_editorial_style()
    plt.rcParams.update({
        # macOS Helvetica.ttc resolves both weights to Regular in this Matplotlib build.
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 8.0,
        "axes.titlesize": 9.0, "axes.labelsize": 8.2, "axes.labelpad": 4,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "legend.fontsize": 7.5,
        "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    return plt.figure(figsize=SIZE, dpi=300, facecolor=WHITE)


# All editorial coordinates are in points from the top left, including image boxes.
def axes(fig, x, y, w, h):
    return fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])


def text(fig, x, y, label, size=7.6, color=GREY, bold=False, ha="left", **kw):
    return fig.text(x/W, 1-y/H, label, va="center", ha=ha, color=color, fontsize=size,
                    weight="bold" if bold else "normal", zorder=15, **kw)


def rule(fig, x1, x2, y, color=LINE, lw=.65):
    fig.add_artist(Line2D([x1/W, x2/W], [1-y/H]*2, lw=lw, color=color,
                          transform=fig.transFigure, solid_capstyle="butt"))


def banner(fig, y, n, title, color):
    return


def title(fig, x, y, letter, label):
    text(fig, x, y-.6, letter, 11.5, INK, True)
    text(fig, x+15, y, label, 9, INK, True)


def key(fig, x, y, marker, color, label, *, open_mark=False, size=7.5):
    fig.add_artist(Line2D([(x+3.5)/W], [1-y/H], marker=marker, ms=5.7, lw=0,
                          markeredgewidth=1.1 if open_mark else .4, markeredgecolor=color,
                          markerfacecolor=WHITE if open_mark else color,
                          transform=fig.transFigure, zorder=13))
    text(fig, x+10, y, label, size)


def scale(ax, mpp, length=20, loc="lower right", bright=False):
    ms.add_scale_bar(ax, length, mpp, WHITE if bright else INK, loc, pad_px=None,
                     pad_frac=.047, fontsize=6.8 if length == 10 or ax.bbox.width < 600 else 7.4,
                     bar_lw=1.9)
    # Include the calibration label in the same collision test as every other label.
    ax.texts[-1]._ignore_overlap_audit = False


def tile(ax, label, color):
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, color=LINE, linewidth=.65)
    ms.add_tile_pill(ax, label, color, fontsize=7.9 if ax.bbox.width < 600 else 8.5,
                     height=14.5/(ax.get_position().height*H))


def cohort_key(fig, x, y, data, gap):
    for i, study in enumerate(COHORTS):
        n = len(data.loc[study])
        key(fig, x + i*gap, y, SYMBOLS[study], COHORT_PAL[study], f"{NAMES[study]} ({n})")


def scatter_by_cohort(ax, data):
    for study in COHORTS:
        xy = data.loc[study].to_numpy()
        ax.scatter(*xy.T, marker=SYMBOLS[study], s=29 if study == "Haist" else 36, alpha=.78,
                   c=COHORT_PAL[study], linewidth=.55, edgecolor=WHITE, zorder=4)


def shift_flip_mask(t):
    readings = pd.read_csv(R38_RESULTS / "phase_readings.csv.gz", float_precision="round_trip",
                           usecols=["study", "field", "cid", "dx", "dy", "vm_CD3"])
    r = readings[(readings.study == t.cohort) & (readings.field == t.field)]
    scores = r.pivot(index=["dx", "dy"], columns="cid", values="vm_CD3")
    aligned = scores.loc[list(map(tuple, t.shifts)), t.cid].to_numpy()
    assert aligned.shape == (11, 36) and np.isfinite(aligned).all()
    z = np.stack([ident.ranked_labels(x, int(t.graph.y_true.sum()), t.graph.ties) for x in aligned])
    changed = (z != z[0]).any(axis=0)
    assert changed.sum() == 8 and len(changed) == 36
    return changed


def haist_story(fig, graphs, bounds):
    banner(fig, 14.5, 1, "MULTI-SHIFT TISSUE INSTABILITY & EQUIDISTANT TRIAD (HAIST LN & SCHÜRCH CRC)", RED)
    h, s = (ms.load_example_tissue(k, fields_cache=graphs) for k in COHORTS[:2])
    tr = ms.load_triad_example()
    assert h.field.startswith("55ed") and h.site == "LN_benign"
    assert s.field.startswith("f05d") and s.site == "CRC_front" and tr.plane_names[2] == "vm_CD3"
    gaps = [3, 11, 11, 3, 11, 3]
    side = (RIGHT-LEFT-sum(gaps))/7
    xs = LEFT + side*np.arange(7) + np.cumsum([0]+gaps)
    for i, tag, name in [(0, "a", "Haist · benign lymph node 55ed"), (2, "b", "11 shifts · 55ed"),
                         (3, "c", "Schürch · CRC invasive front f05d"),
                         (5, "d", "Haist · equidistant T–B–stromal triad")]:
        title(fig, xs[i], 39.5, tag, name)
    top = 67
    a1, a2, b, c1, c2, d1, d2 = [axes(fig, x, top, side, side) for x in xs]
    a1.imshow(h.rgb)
    for code, marker, col in [(1, "o", BLUE), (0, "s", GOLD)]:
        a1.scatter(*h.xy_px[h.graph.y_true == code].T, marker=marker, s=15, color=col,
                   edgecolor=WHITE, lw=.6)
    tile(a1, "H&E · reference labels", GREY)
    scale(a1, h.mpp, loc="lower left", bright=True)
    for ax, t in [(a2, h), (c1, s)]:
        ax.imshow(ms.render_mif_composite(t.dna, t.cd3, t.cd20))
        tile(ax, f"Measured mIF · n = {t.graph.n}", BLUE)
        scale(ax, t.mpp, loc="lower left" if t is h else "lower right", bright=True)
    text(fig, xs[2]-5.5, top+side/2, "›", 14, MIST, True, "center")
    nt = int(h.graph.y_true.sum())
    key(fig, xs[0]+3, 197, "o", BLUE, f"T cell ({nt})")
    key(fig, xs[0]+62, 197, "s", GOLD, f"B cell ({h.graph.n-nt})")
    for dx, label, col in [(0, "DNA", BLUE), (37, "CD3", JADE), (72, "CD20", GOLD)]:
        key(fig, xs[1]+dx, 197, "s", col, label)
    text(fig, xs[0]+3, 211, "Matched field · reference T and B labels on H&E")

    flips = shift_flip_mask(h)
    sd = h.vm_cd3.std(axis=0)
    im = b.imshow(sd, cmap=ms.CMAP_SHIFT, vmin=0, vmax=np.percentile(sd, 99.2))
    for mask, col, area, lw in [(~flips, WHITE, 14, .68), (flips, BLUE, 39, 1.3)]:
        b.scatter(*h.xy_px[mask].T, s=area, facecolor="none", edgecolor=col, lw=lw)
    tile(b, "Virtual CD3 · shift SD", RED)
    scale(b, h.mpp, loc="lower left")
    key(fig, xs[2]+3, 197, "o", BLUE, f"{flips.sum()}/{len(flips)} flips · 4 µm discs", open_mark=True)
    cb = fig.colorbar(im, cax=axes(fig, xs[2]+14, 208, side-44, 5.2), orientation="horizontal")
    cb.set_ticks([])
    cb.outline.set(edgecolor=LINE, linewidth=.5)
    text(fig, xs[2]+3, 210.6, "0", 7.3)
    text(fig, xs[2]+side-3, 210.6, f"{im.norm.vmax:.3f}", 7.3, ha="right")

    g = s.graph
    z = ident.ranked_labels(g.scores["vm_CD3"], int(g.y_true.sum()), g.ties)
    sc = bounds[(bounds.study == s.cohort) & (bounds.field == s.field) & (bounds.model == "vm_CD3")]
    assert len(sc) == 1
    r = sc.iloc[0]
    np.testing.assert_allclose([ident.mixing_stats(g, lab)["D"] for lab in [g.y_true, z]],
                               [r.D_true, r.D_pred], atol=1e-12)
    ms.draw_spatial_graph_on_tissue(c2, s.rgb, s.xy_px, g.edges_u, g.edges_v, z,
                                    highlight_nodes=np.flatnonzero(z != g.y_true), node_size=15)
    tile(c2, "Virtual CD3 · oracle top-k", TEAL)
    scale(c2, s.mpp)
    text(fig, xs[3], 197, f"D  {signed(r.D_true,3)} → {signed(r.D_pred,3)}", 8.2, INK, True)
    text(fig, xs[4], 197, f"Outer [{signed(r.inv_L_dual,3)}, {signed(r.inv_U_dual,3)}]", 8.0, RED, True)
    key(fig, xs[3], 211, "o", RED, "Misclassified cell", open_mark=True)
    key(fig, xs[3]+88, 211, "_", TEAL, "T–B edge")
    key(fig, xs[3]+148, 211, "_", MIST, "Same type")

    d1.imshow(tr.rgb)
    vm = tr.planes[2]
    d2.imshow(vm, cmap=ms.CMAP_VM, vmin=np.percentile(vm, 2), vmax=np.percentile(vm, 99))
    for ax, label, col in [(d1, "H&E · reference cells", INDIGO), (d2, "Virtual CD3 · 1c scale", TEAL)]:
        tile(ax, label, col)
        scale(ax, tr.mpp, length=10, bright=ax is d1)
        for role, (px, py), color, (dx, dy) in zip(tr.roles, tr.centres, [BLUE, GOLD, INDIGO],
                                                    [(0, -15), (-17, 0), (0, 16)]):
            ax.scatter(px, py, s=104, facecolor="none", edgecolor=color if ax is d1 else WHITE, lw=1.45)
            ax.text(px+dx, py+dy, role, fontsize=7.4, color=WHITE, weight="bold",
                    va="center", ha="center", bbox=dict(boxstyle="circle,pad=.21", fc=color, ec=WHITE, lw=.55))
    for j, (role, color) in enumerate(zip(["T", "B", "C (stroma)"], [BLUE, GOLD, INDIGO])):
        key(fig, xs[5]+[2, 71, 140][j], 197, "o", color, f"{role}  {tr.values[j, 2]:.3f}")
    text(fig, xs[5]+2, 211, "Cell means · virtual CD3 at the three marked positions")


def paired_ensemble(summary):
    """Reproduce just the M4 lag-7 and persistence readouts, without refitting or solving."""
    dense = pd.read_csv(R38_RESULTS / "vm_dense.csv.gz", float_precision="round_trip")
    rows = []
    for _, field in dense.groupby("field", sort=False):
        f = field.sort_values(["offset", "cid"])
        g = cor.make_field_graph(f[f.offset == 0])
        assert np.array_equal(f.offset.values, np.repeat(np.arange(-14, 15), g.n))
        assert np.all(f.cid.values.reshape(29, g.n) == g.cid)
        scores = f.vm_CD3.values.reshape(29, g.n)
        u, v = g.edges_u, g.edges_v
        tb = g.y_true[u] != g.y_true[v]
        for method, shifts in zip(METHODS, [[0], [-1, 0, 1], [-5, 0, 5]]):
            # M4 uses offsets -9..+2 as starts and -2..+9 as ends.
            s = scores[np.arange(5, 24)[:, None] + shifts].mean(axis=1)
            z = np.stack([cor.ranked_call(x, int(g.y_true.sum()), g.ties) for x in s])
            edges = z[:, u] != z[:, v]
            rows.append((g.study, g.patient, method, (edges[:12] != edges[7:]).mean(),
                         (~edges[:12, tb].any(axis=0)).mean() if tb.any() else np.nan))
    rates = pd.DataFrame(rows, columns=["study", "patient", "method", FLIP, MISS])
    means = rates.groupby(["study", "method"])[[FLIP, MISS]].mean()
    np.testing.assert_allclose(means, summary.loc[means.index, [FLIP, MISS]], atol=1e-12)
    view = rates.set_index(["study", "patient", "method"]).unstack("method")
    assert len(view) == 64 and view[FLIP].notna().all().all()
    delta = (view.xs("spread", axis=1, level=1) - view.xs("adjacent", axis=1, level=1))
    np.testing.assert_allclose(delta.groupby("study").mean(),
                               summary.xs("spread_minus_adjacent", level=1)[[FLIP, MISS]].sort_index(),
                               atol=1e-12)
    assert delta[MISS].isna().sum() == 1  # One Schürch field has no reference T–B edge.
    return 100 * delta.dropna()


def stability(fig):
    banner(fig, 233, 2, "SAME-COMPUTE STABILITY PARADOX: SMOOTHER PREDICTIONS PRESERVE MISSED CONTACTS", TEAL)
    source = read("m4_ensemble_certification.csv")
    tab = source[(source.model == "vm_CD3") & (source.threshold_mode == "oracle_k")]
    tab = tab.set_index(["study", "method"]).sort_index()
    pairs = paired_ensemble(tab)
    start = [LEFT, 307, 597]
    title(fig, start[0], 260, "e", "Lag-7 edge flips · oracle top-k")
    title(fig, start[1], 260, "f", "T–B contacts missed at all 12 positions")
    title(fig, start[2], 260, "g", "Paired patient changes · Disp-3 minus Adj-3")
    method_cols = (PAL["MIST_LT"], GOLD, TEAL)
    for i, label in enumerate(("Single", "Adj-3", "Disp-3")):
        key(fig, start[0]+i*55, 280, "s", method_cols[i], label)
    text(fig, start[0]+160, 280, "Mean and 95% bootstrap CI")
    key(fig, start[1], 280, "D", INK, "Oracle NI (92–100%)", open_mark=True)
    text(fig, start[1]+102, 280, "Same methods and 95% CIs as in e")
    cohort_key(fig, start[2]+4, 280, pairs, 91)
    ax_e, ax_f, ax_g = [axes(fig, x+34, 302, w, 207) for x, w in zip(start, (234, 234, 241))]
    chosen = tab.loc[pd.MultiIndex.from_product([COHORTS, METHODS])]
    # Exclude the one undefined T–B denominator only from the miss endpoint.
    counts = tab.xs("single", level=1).patients
    ns = pairs.groupby(level=0).size()
    assert (counts-ns).to_dict() == {"Haist": 0, "Orion": 0, "Schurch": 1}
    for ax, metric, ymax, ticks, ylabel in [
            (ax_e, FLIP, 38, np.arange(0, 36, 5), "Edges that changed type (%)"),
            (ax_f, MISS, 109, np.arange(0, 101, 20), "Persistent T–B misses or oracle NI (%)")]:
        ax.set(xlim=(-.51, 2.51), ylim=(0, ymax), yticks=ticks, ylabel=ylabel)
        ax.grid(axis="y")
        sample_sizes = [f"n = {counts[c]}" if ax is ax_e else f"Miss n={ns[c]} · NI n={counts[c]}"
                        for c in COHORTS]
        ax.set_xticks(range(3), [f"{NAMES[c]}\n{n}" for c, n in zip(COHORTS, sample_sizes)])
        ax.tick_params(axis="x", length=0, pad=5)
        for mi, (method, col) in enumerate(zip(METHODS, method_cols)):
            t = chosen.xs(method, level=1).loc[list(COHORTS)]
            val, lo, hi = (100*t[metric+k].to_numpy() for k in ("", "_lo", "_hi"))
            offsets = np.arange(3)+(mi-1)*.251
            ax.bar(offsets, val, width=.214, color=col, edgecolor=WHITE, lw=.4, zorder=2)
            ax.errorbar(offsets, val, yerr=[val-lo, hi-val], fmt="none", ecolor=GREY, lw=.9,
                        capsize=2, capthick=.9, zorder=3)
            if ax is ax_f:
                ax.scatter(offsets, t.oracle_non_identifiable*100, marker="D", s=23,
                           facecolor=WHITE, edgecolor=INK, lw=1, zorder=4)
        for j, cohort in enumerate(COHORTS):
            adj, disp = (tab.loc[(cohort, method), metric] for method in METHODS[1:])
            change = (signed(100*(disp/adj-1), 1)+"%" if ax is ax_e else
                      signed(100*(disp-adj), 1)+" pp")
            ax.text(j, 1.032, change, transform=ax.get_xaxis_transform(), ha="center", va="center",
                    color=TEAL if ax is ax_e else RED, fontsize=8, weight="bold")
    a, d = (tab.xs(k, level=1) for k in METHODS[1:])
    cert = [int((t.n_certified_mixed+t.n_certified_segregated).sum()) for t in (a, d)]
    assert cert == [2, 1] and chosen.n_undecided.sum() == 0
    rate = 100*(d[FLIP]/a[FLIP]-1)
    diff = 100*(d[MISS]-a[MISS])
    text(fig, start[0], 546, f"Haist   {100*a.at['Haist', FLIP]:.1f}% → {100*d.at['Haist', FLIP]:.1f}%"
         f"   ({signed(rate.Haist,1)}%)", 8.4, TEAL, True)
    text(fig, start[0], 560, f"Disp-3 reduced flips by {abs(rate.max()):.1f}–{abs(rate.min()):.1f}% versus Adj-3.")
    text(fig, start[0], 573, "Shift offsets   Adj-3 (−1, 0, +1)    Disp-3 (−5, 0, +5)")
    text(fig, start[1], 546, f"Haist   {100*a.at['Haist', MISS]:.1f}% → {100*d.at['Haist', MISS]:.1f}%"
         f"   ({signed(diff.Haist,1)} pp)", 8.4, RED, True)
    text(fig, start[1], 560, f"Misses rose by {diff.min():.1f}–{diff.max():.1f} pp. Oracle certificates fell from "
         f"{cert[0]} to {cert[1]} of 64.")
    text(fig, start[1], 573, "NI = non-identifiable. Panel b shows a separate 11-shift series.")

    ax_g.set(xlim=(-32, 2.5), ylim=(-4, 106), xticks=np.arange(-30, 1, 5), yticks=np.arange(0, 101, 20),
             xlabel="Δ edge flips (percentage points)", ylabel="Δ persistent T–B misses (percentage points)")
    ax_g.grid()
    ax_g.axhline(0, lw=.8, color=MIST)
    ax_g.axvline(0, lw=.8, color=MIST)
    scatter_by_cohort(ax_g, pairs)
    corr = pairs.corr(method="spearman").iloc[0, 1]
    both = int(((pairs[FLIP] < 0) & (pairs[MISS] > 0)).sum())
    zero = int((pairs == 0).all(axis=1).sum())
    ax_g.text(.872, .858, f"Spearman ρ = {signed(corr)}", size=9, color=INK, weight="bold",
              ha="right", transform=ax_g.transAxes, bbox=dict(fc=WHITE, ec="none", pad=1.5))
    ax_g.text(.872, .790, f"{len(pairs)} paired patients, {zero} at (0, 0)", size=8, color=GREY,
              ha="right", transform=ax_g.transAxes, bbox=dict(fc=WHITE, ec="none", pad=1.5))
    text(fig, start[2], 546, f"{both}/{len(pairs)} had fewer flips and more persistent misses", 8.3, INK, True)
    text(fig, start[2], 560, "One Schürch field had no reference T–B edge. Its patient")
    text(fig, start[2], 573, "contributes to edge flips and certification only.")
    print(f"M4 | 8/36 flips | paired {len(pairs)}/64 | fewer flips + more misses {both}/{len(pairs)} "
          f"| Spearman rho={corr:.6f}")


def morphotype(fig):
    groups = [("NK", "NK (CD3⁻)"), ("plasma", "Plasma"), ("myeloid_macrophage_DC", "Myeloid"),
              ("granulocyte", "Granulocyte"), ("stromal_vascular", "Stromal / vascular"),
              ("tumor_epithelial", "Tumor / epith.")]
    m = read("m4_mechanistic_morphotype.csv").set_index(["comparator_group", "marker"])
    title(fig, LEFT, 618, "h", "Haist · matched triplet separation")
    key(fig, LEFT, 639, "D", RED, "Virtual CD3, matched T > B", open_mark=True)
    key(fig, LEFT+130, 639, "o", RED, "Virtual CD3, T > C")
    key(fig, LEFT, 653, "s", INDIGO, "Virtual CD45, T > C")
    key(fig, LEFT+130, 653, "^", JADE, "Measured CD3, T > C")
    ax = axes(fig, LEFT+70, 672, 190, 222)
    ax.set(xlim=(39, 102), xticks=np.arange(40, 101, 10), ylim=(-.55, 5.6),
           xlabel="Triplets with higher T-cell signal (%, 95% CI)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x")
    ax.axvline(50, lw=.9, color=MIST, ls=(0, (3, 2)))
    labels = []
    for i, (code, label) in enumerate(groups):
        y = 5-i
        v, c, measured = [m.loc[(code, marker)] for marker in ("vm_CD3", "vm_CD45", "actual_CD3")]
        labels.append(f"{label}\n(n = {int(v.patients)})")
        assert np.isfinite(v.p_holm_gap)
        if i == 0:
            ax.axhspan(y-.47, y+.49, color=PAL["CORAL_LT"], lw=0, zorder=0)
        if i:
            ax.axhline(y+.5, color=LINE, lw=.55, zorder=0)
        x0, x1 = 100*v.TB, 100*v.TC
        # Each class supplies both endpoints. Separate the nearly coincident NK marks vertically.
        y0, y1 = (.32, .10) if code == "NK" else (.24, .24)
        ax.plot([x0, x1], [y+y0, y+y1], color=PAL["CORAL_MID"], lw=2.2, zorder=2)
        ax.scatter(x0, y+y0, marker="D", s=22, facecolor=WHITE, edgecolor=RED, lw=1, zorder=5)
        for row, dy, marker, col in [(v, y1, "o", RED), (c, -.10 if code == "NK" else 0, "s", INDIGO),
                                      (measured, -.32 if code == "NK" else -.24, "^", JADE)]:
            ax.hlines(y+dy, 100*row.TC_lo, 100*row.TC_hi, color=col, lw=1.05, zorder=3)
            ax.scatter(100*row.TC, y+dy, s=29, marker=marker, color=col, ec=WHITE, lw=.55, zorder=4)
    ax.set_yticks(range(5, -1, -1), labels)
    v, m0 = m.loc[("NK", "vm_CD3")], m.loc[("NK", "actual_CD3")]
    text(fig, LEFT, 934, f"NK   {100*v.TC:.1f}% vs {100*v.TB:.1f}%    Holm P = {v.p_holm_gap:.4f}", 8.3, RED, True)
    text(fig, LEFT, 948, f"Measured CD3 ranked T above NK in {100*m0.TC:.1f}% on average.")
    text(fig, LEFT, 961, "Each diamond uses the T–B pairs for that comparator (C).")


def error_controls(fig):
    summary = read("m4_spatial_error_corr.csv").set_index(["study", "model"])
    patients = _compute_patient_rho_err().pivot(index=["study", "patient"], columns="model",
                                                values="rho_err_signed")
    xy = patients[["vm_CD3", RANK]].dropna()
    assert len(xy) == 110 and len(patients) == 112
    left, right = 296, 629
    title(fig, left, 618, "i", "Signed spatial error autocorrelation")
    title(fig, right, 618, "j", "CD3 errors after within-class reranking")
    text(fig, left, 640, "Patient distributions · one dot per evaluable patient")
    text(fig, left, 656, "Marker / cohort", 7.5, INK, True)
    text(fig, 610, 656, f"Med ({PH})", 7.5, INK, True, "right")
    ax = axes(fig, left+67, 672, 183, 222)
    ax.set_xscale("symlog", linthresh=.3, linscale=.66)
    ax.set(xlim=(-2.65, 1.86), ylim=(-.45, 8.61), xlabel=f"Signed {RHO}  (symmetric log scale)")
    ax.set_xticks([-2, -.5, 0, .5, 1.5], ["−2", "−0.5", "0", "0.5", "1.5"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(0, color=GREY, ls=(0, (3, 2)), lw=.85)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0, pad=5)
    labs = []
    rng = np.random.default_rng(39)
    for group, (model, label, color) in enumerate([("vm_CD3", "Virtual CD3", RED),
                                                   ("vm_CD45", "Virtual CD45", INDIGO),
                                                   (RANK, "CD3 by CD45", TEAL)]):
        for i, study in enumerate(COHORTS):
            ypos = 8-3*group-i
            vals = patients.loc[study, model].dropna().to_numpy()
            row = summary.loc[(study, model)]
            med = np.median(vals)
            np.testing.assert_allclose(med, row.rho_err_signed_median, atol=1e-12)
            assert len(vals) == row.patients_with_errors
            ms.draw_raincloud_h(ax, ypos, vals, color, height=.38, rng=rng, dot_size=8, diamond_x=med)
            p = row.rho_err_signed_p_sign_holm
            ph = "<0.001" if p < .001 else f"{p:.3f}"
            ax.text(1.35, ypos, f"{signed(med,3)} ({ph})", va="center", ha="right", fontsize=7.3,
                    transform=ax.get_yaxis_transform(), color=INK if group == 0 else GREY)
            labs.append(f"{label}\n{NAMES[study]} ({len(vals)})" if i == 0 else f"{NAMES[study]} ({len(vals)})")
        if group < 2:
            yy = 672 + (8.61-(5.5-3*group))*222/9.06
            rule(fig, left, 610, yy)
    ax.set_yticks(range(8, -1, -1), labs)
    for lab, col in zip(ax.get_yticklabels()[::3], (RED, INDIGO, TEAL)):
        lab.set(color=col, weight="bold")
    max_p = summary.xs("vm_CD3", level=1).rho_err_signed_p_sign_holm.max()
    assert (summary.xs("vm_CD3_minus_vm_CD45_rank", level=1).rho_err_signed_p_holm == 1).all()
    text(fig, left, 934, f"Virtual CD3   Holm sign-test P ≤ {max_p:.4f}", 8.3, INK, True)
    text(fig, left, 948, "Diamonds mark patient medians. CD3 scores were reranked by")
    text(fig, left, 961, "virtual CD45 within each reference class. All three medians stay positive.")

    cohort_key(fig, right, 640, xy, 85)
    text(fig, right, 656, f"{len(xy)}/{len(patients)} paired patients · dashed line marks equality")
    ax = axes(fig, right+35, 672, 208, 208)
    for setter in (ax.set_xscale, ax.set_yscale):
        setter("symlog", linthresh=.3, linscale=.66)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    lim = [-2.45, .66]
    ticks = [-2, -.5, 0, .3, .6]
    for setter in (ax.set_xticks, ax.set_yticks):
        setter(ticks, ["−2", "−0.5", "0", "0.3", "0.6"])
    ax.set(xlim=lim, ylim=lim, xlabel=f"Virtual CD3  {RHO}", ylabel=f"CD3 ranked by virtual CD45  {RHO}")
    ax.grid()
    ax.plot(lim, lim, ls=(0, (4, 3)), color=GREY, lw=1, zorder=2)
    scatter_by_cohort(ax, xy)
    corr = xy.corr(method="spearman").iloc[0, 1]
    text(fig, right, 920, f"Spearman ρ = {signed(corr)} · symmetric log axes", 7.6)
    text(fig, right, 934, "Paired difference   Holm P = 1.0 in each cohort", 8.3, TEAL, True)
    text(fig, right, 948, "Clustering persists with pan-leukocyte ranks.")
    text(fig, right, 961, "This pattern alone cannot establish T-cell specificity.")


def build_fig3(graphs, bounds):
    fig = page()
    haist_story(fig, graphs, bounds)
    stability(fig)
    banner(fig, 591, 3, "MORPHOTYPE CONFOUNDING & SPATIAL ERROR AUTOCORRELATION", BLUE)
    morphotype(fig)
    error_controls(fig)
    return fig



FOUR = [LEFT, 235, 453.6, 672.2]
COL = RIGHT-FOUR[-1]


def orion_story(fig, graphs):
    banner(fig, 14.5, 1, "MULTI-GRAPH TOPOLOGIES & mSIGHT CONTACT HUBS (ORION CRC 6d96)", BLUE)
    t = ms.load_example_tissue("Orion", fields_cache=graphs[ANN])
    assert t.field.startswith("6d96")
    ann = t.graph
    clin, nn = [next(g for g in graphs[name] if g.field == t.field and g.study == "Orion")
                for name in (CLIN, m5.KNN)]
    for graph in [clin, nn]:
        np.testing.assert_array_equal(ann.cid, graph.cid)
        np.testing.assert_array_equal(ann.y_true, graph.y_true)
    y = ann.y_true
    close = clin.edge_dist < 8
    assert (ann.m, clin.m, int(close.sum()), nn.m) == (90, 116, 26, 127)
    hubs, f, delta = _msight_t_contact_indicators(clin, y)
    np.testing.assert_allclose([f, delta], [m5.ftb(clin, y), m5.delta_ftb(clin, y)])
    assert (hubs.sum(), y.sum()) == (21, 30)
    heading = ["Annulus · 8–20 µm", "Clinical radius · 0–20 µm", "Symmetric 6-NN",
               f"mSIGHT {FTB} · 0–20 µm"]
    pills = [f"m = {ann.m} edges", f"m = {clin.m} edges  (+{close.sum()} close)",
             f"m = {nn.m} edges", f"F = {f:.2f}     Δ = {signed(delta)}     {hubs.sum()}/{y.sum()} hubs"]
    for i, (x, graph, color) in enumerate(zip(FOUR, [ann, ann, nn, clin], [BLUE, RED, GREY, TEAL])):
        title(fig, x, 39.5, "abcd"[i], heading[i])
        ax = axes(fig, x, 68, COL, COL)
        ms.draw_spatial_graph_on_tissue(ax, t.rgb, t.xy_px, graph.edges_u, graph.edges_v, y,
                                        fade_he=.67, node_size=32)
        if i == 1:
            u, v = clin.edges_u[close], clin.edges_v[close]
            ax.add_collection(LineCollection(np.stack([t.xy_px[u], t.xy_px[v]], axis=1),
                                             colors=RED, linewidths=1.7, alpha=.94, zorder=5))
        if i == 3:
            ax.scatter(*t.xy_px[hubs == 1].T, s=87, facecolor="none", edgecolor=JADE,
                       lw=1.45, zorder=7)
            ax.scatter(*t.xy_px[(hubs == 0) & (y == 1)].T, s=32, facecolor=GREY, edgecolor=WHITE,
                       lw=.75, zorder=8)
        tile(ax, pills[i], color)
        scale(ax, t.mpp)
        if i < 3:
            text(fig, .5*(x+COL+FOUR[i+1]), 68+COL/2, "›", 18, MIST, True, "center")
    key(fig, FOUR[0], 285, "o", BLUE, f"T ({y.sum()})")
    key(fig, FOUR[0]+40, 285, "s", GOLD, f"B ({len(y)-y.sum()})")
    key(fig, FOUR[0]+78, 285, "_", TEAL, "T–B edge")
    key(fig, FOUR[0]+133, 285, "_", MIST, "Same type")
    key(fig, FOUR[1], 285, "_", RED, "Added contacts at <8 µm")
    text(fig, FOUR[2], 285, "Either cell is among the other’s six nearest neighbors.")
    key(fig, FOUR[3], 285, "o", JADE, "T with ≥1 B neighbor", open_mark=True)
    key(fig, FOUR[3]+102, 285, "o", GREY, "T without B contact")


def audit_cells(fig):
    x, x2 = FOUR[:2]
    title(fig, x, 336, "e", "Graph sensitivity · virtual CD3")
    title(fig, x2, 336, "f", f"mSIGHT {FTB} · exact MILP")
    graphs = read("m5_multigraph_nonoracle.csv")
    contact = read("m5_msight_summary.csv")
    detail = [read("m5_"+path+".csv.gz", usecols=["status", "solver_gap"])
              for path in ("multigraph_fields", "msight_ftb_bounds")]
    for summary, fields in zip((graphs, contact), detail):
        pooled = summary[summary.study == "All_112pts"]
        assert pooled.n_fields.sum() == len(fields)
        assert pooled.n_undecided.sum() == (fields.status == "undecided").sum() == 0
    n_solve = sum(len(df) for df in detail)
    n_open = sum((df.solver_gap > 1e-8).sum() for df in detail)
    assert n_solve == 17150 and n_open == 9341
    brute = read("m5_msight_bruteforce.csv")
    assert len(brute) == 980 and brute.max_err.max() < 2.65e-13

    g = graphs.query("study == 'All_112pts' & model == 'vm_CD3' & rule == 'youden_z'").set_index("graph")
    assert len(g) == 3 and (g.n_fields == 686).all()
    text(fig, x, 355, "Non-oracle youden_z · 686 fields, 112 patients")
    text(fig, x, 375, "Graph", 7.6, INK, True)
    text(fig, x+82, 375, "Paired Δr", 7.6, INK, True, "center")
    text(fig, x+147, 375, PH, 7.6, INK, True, "center")
    text(fig, x+COL, 375, "Field NI", 7.6, INK, True, "right")
    ax = axes(fig, x+42, 386, 79, 132)
    ax.set(xlim=(0, .12), ylim=(-.5, 2.5), yticks=[])
    ax.set_xticks([0, .05, .1], ["0", "0.05", "0.10"])
    ax.grid(axis="x")
    ax.set_xlabel("Newman Δr")
    for i, (graph, lab) in enumerate([(ANN, "8–20 µm"), (CLIN, "0–20 µm"), (m5.KNN, "6-NN")]):
        r = g.loc[graph]
        yc = 408+44*i
        text(fig, x, yc-5, lab, 7.6, INK)
        text(fig, x, yc+6, f"n = {r.n_pt_delta_r:.0f}", 7.2)
        ax.hlines(2-i, 0, r.pt_delta_r, lw=2.1, color=PAL["CERULEAN_MID"])
        ax.scatter(r.pt_delta_r, 2-i, marker="o", s=33, color=BLUE, ec=WHITE, lw=.6, zorder=3)
        ax.text(r.pt_delta_r/2, 2-i+.14, signed(r.pt_delta_r, 3), color=BLUE, size=7.4, weight="bold",
                va="bottom", ha="center")
        text(fig, x+147, yc, f"{r.p_holm_delta_r:.5f}", 7.3, GREY, ha="center")
        text(fig, x+COL, yc, f"{100*r.frac_ni_any:.2f}%", 7.6, RED, True, "right")
    text(fig, x, 557, f"0/{n_solve:,} undecided signs across all M5 fits", 8, INK, True)
    text(fig, x, 570, f"{n_open:,} fits retained an open endpoint gap.")
    text(fig, x, 583, "NI = non-identifiable, including zero-compatible fits.")
    text(fig, x, 595, "Δr is the within-patient shift from reference to prediction.")

    f = contact.set_index(["graph", "model", "rule", "exact_counts", "study"])
    specs = [(CLIN, "vm_CD3", "top_k", True, "All_112pts"),
             (ANN, "vm_CD3", "top_k", True, "All_112pts"),
             (CLIN, "vm_CD3", "youden_z", False, "All_112pts"),
             (CLIN, "actual_T", "youden_raw", False, "Orion")]
    labels = ["Oracle top-k\n0–20 µm", "Oracle top-k\n8–20 µm", "OOF youden_z\n0–20 µm", "Meas. CD3\nOrion, 0–20 µm"]
    text(fig, x2, 355, "Virtual CD3 in all cohorts and measured CD3 in Orion")
    text(fig, x2, 375, "Rule / graph", 7.6, INK, True)
    text(fig, x2+110, 375, "Centered shift (pp)", 7.6, INK, True, "center")
    text(fig, x2+COL-2, 375, PH, 7.6, INK, True, "right")
    ax = axes(fig, x2+64, 386, 98, 132)
    ax.set(xlim=(-5, 5), ylim=(-.5, 3.5), yticks=[], xticks=[-4, -2, 0, 2, 4])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=MIST, lw=.85)
    ax.grid(axis="x")
    ax.set_xlabel(r"Predicted minus true $\Delta_{\mathrm{T}\to\mathrm{B}}$ (pp)")
    for i, spec in enumerate(specs):
        r = f.loc[spec]
        y = 3-i
        shift = 100*r.pt_delta_Delta
        col = [RED, RED, BLUE, JADE][i]
        text(fig, x2, 402.5+33*i, labels[i], 7.3, INK)
        ax.hlines(y, 0, shift, color=col, lw=2)
        ax.scatter(shift, y, s=34, color=col, ec=WHITE, lw=.5, zorder=3)
        ax.text(.58*np.sign(-shift), y, signed(shift), ha="left" if shift < 0 else "right",
                va="center", size=7.6, color=col, weight="bold")
        p = r.p_holm_delta_Delta
        text(fig, x2+COL, 402.5+33*i, "1.0" if p == 1 else f"{p:.5f}", 7.5, GREY, ha="right")
    oof, measured = [f.loc[spec] for spec in specs[2:]]
    text(fig, x2, 557, f"OOF raw F   {oof.pt_F_true:.3f} → {oof.pt_F_pred:.3f}", 8, BLUE, True)
    text(fig, x2, 570, f"Orion · measured CD3 certified {100*measured.frac_cert:.1f}% of fields.")
    text(fig, x2, 583, "Δ subtracts the random-label expectation.")
    text(fig, x2, 595, f"{PH} denotes Holm-adjusted P throughout.")
    print(f"M5 | Orion m=90/116/127 | hubs=21/30 | undecided=0/{n_solve} | open gaps={n_open}")


def tile_data(audit, geo):
    """Read only the registered windows. Use exactly M8's registration and frozen off-fold ranks."""
    d = m8.region_tables([])
    d = d.loc[d.study == "Orion"]
    marker_means = {k: "mean" for k in d if k.split("_")[-1] in ("CD3", "CD20", "CK")}
    tiles = d.groupby(["pid", "specimen", "window"], sort=False, as_index=False).agg(
        dict(study="first", site="first", split="first", x="first", y="first", square_um="first",
             **marker_means))
    geometry, components = m8.crop_components("Orion", tiles)
    for key in ["eligible_windows", "eligible_patients", "n_eligible_components", "central_gap_um"]:
        np.testing.assert_allclose(geometry[key], geo[key])
    kept = np.concatenate(components)
    labels = {}
    for axis, pos, neg, models in m8.AXES:
        ref = m8.rank_comparison(tiles, pos, neg) > 0
        labels[axis, "Reference"] = ref
        for prefix in models:
            name = m8.REGION_MODELS[prefix]
            z = m8.rank_comparison(tiles, prefix+"_"+pos, prefix+"_"+neg) > 0
            labels[axis, name] = z
            np.testing.assert_allclose((ref[kept] != z[kept]).mean(), audit.loc[(axis, name), "error_rate"])
    return tiles, components, labels


def regions(fig):
    x, right = FOUR[2:]
    title(fig, x, 336, "g", "Orion · regional enrichment")
    title(fig, right, 336, "h", "Registered Orion tile grid")
    df = read("m8_multimodel_regions.csv")
    geo = df[(df.section == "geometry") & (df.study == "Orion")].iloc[0]
    spatial = df[(df.section == "spatial_validation") & (df.study == "Orion")]
    # One set of predictions is reused at three sampling fractions. Never pool these rows.
    cols = ["marker_axis", "model", "n_labels", "n_units", "n_fields", "n_edges", "error_rate",
            "n_certified_patients", "n_certified_components", "n_patients_also_in_R38", "budget",
            "CK_query", "CK_reference"]
    audit = spatial[cols].drop_duplicates().set_index(["marker_axis", "model"])
    assert len(audit) == 4 and audit.index.is_unique
    assert (audit.n_labels == 1164).all() and (audit.n_units == 23).all()
    assert (audit.n_fields == 83).all() and (audit.n_edges == 1541).all()
    assert (audit.budget == "observed_FP_FN_caps").all() and (audit.n_patients_also_in_R38 == 16).all()
    assert (audit.n_certified_patients == 0).all()
    tb, ck = "CD3_vs_CD20", "CK_vs_CD3"
    vm, hp, hipi = "VirTues-M2", "HistoPlexer", "HIPI"
    order = [(tb, vm), (tb, hp), (tb, hipi), (ck, vm)]
    assert [audit.loc[item, "n_certified_components"] for item in order] == [0, 0, 0, 7]
    keratin = audit.loc[order[-1]]
    assert (keratin.CK_query, keratin.CK_reference) == ("KRT8 (P05787)", "Pan-CK")
    text(fig, x, 355, "1,164 tiles · 23 patients · 83 components · 1,541 edges")
    text(fig, x, 375, "Model / axis", 7.6, INK, True)
    text(fig, x+111, 375, "Tile error", 7.6, INK, True, "center")
    text(fig, x+COL, 375, "Cert. comp.", 7.6, INK, True, "right")
    ax = axes(fig, x+65, 386, 92, 132)
    ax.set(xlim=(0, 60), ylim=(-.5, 3.5), yticks=[], xticks=[0, 20, 40, 60], xlabel="Misclassified tiles (%)")
    ax.grid(axis="x")
    for i, item in enumerate(order):
        r = audit.loc[item]
        axis_label = "CD3 / CD20" if i < 3 else "KRT8 / CD3"
        col = (RED, GOLD, INDIGO, TEAL)[i]
        yc = 402.5+33*i
        text(fig, x, yc-5.5, item[1], 7.5, INK, True)
        text(fig, x, yc+5.5, axis_label, 7.3)
        rate = r.error_rate*100
        ax.barh(3-i, rate, height=.55, color=col, zorder=2)
        ax.text(rate-2.5, 3-i, f"{rate:.1f}%", color=INK if col == GOLD else WHITE, weight="bold",
                ha="right", va="center", fontsize=7.7)
        text(fig, x+COL-3, yc, f"{int(r.n_certified_components)}/83", 7.8, TEAL if i == 3 else GREY,
             i == 3, "right")
    text(fig, x, 557, "Each model–marker pair certified 0/23 patients", 8.0, INK, True)
    text(fig, x, 570, "Retrospective FP/FN caps · 16/23 also in the cell cohort")
    text(fig, x, 583, f"{keratin.CK_query} uses {keratin.CK_reference} as its reference.")
    text(fig, x, 595, f"Measurement squares are {geo.central_gap_um:.2f} µm apart at their edges.")

    tiles, comps, z = tile_data(audit, geo)
    ids = max(comps, key=len)  # Choose by geometry only, before looking at prediction errors.
    frame = tiles.loc[ids]
    assert len(ids) == geo.max_component and frame.pid.nunique() == 1
    xy = frame[["x", "y"]].to_numpy()
    coords = (xy-xy.min(axis=0)) / 512
    assert np.all(coords == coords.round())
    u, v = coords.astype(int).T
    h, w = v.max()+1, u.max()+1
    text(fig, right, 355, f"Patient {frame.pid.iloc[0][:4]} · largest component ({len(ids)} tiles)")
    key(fig, right, 373, "s", TEAL, "Higher first marker")
    key(fig, right+104, 373, "s", PAL["MIST_LT"], "Lower or tied")
    entries = [(tb, "Reference", "CD3 / CD20 · ref."), (tb, vm, vm),
               (tb, hp, hp), (tb, hipi, hipi),
               (ck, "Reference", "Pan-CK / CD3 · ref."), (ck, vm, "KRT8 / CD3 · VM")]
    # Coordinates index source crops. The map is categorical, not a cell-contact graph.
    for idx, (axis, name, label) in enumerate(entries):
        row, col = divmod(idx, 2)
        mid = right+COL*(.25+.5*col)
        y = 383+row*66
        ax = axes(fig, mid-w*1.95, y, w*3.9, h*3.9)
        ax.set(xlim=(-.5, w-.5), ylim=(h-.5, -.5), xticks=[], yticks=[], aspect="equal")
        ax.set_axis_off()
        values = z[axis, name][ids]
        for px, py, bit in zip(u, v, values):
            ax.add_patch(Rectangle((px-.47, py-.47), .94, .94,
                                   fc=TEAL if bit else PAL["MIST_LT"], ec="none"))
        text(fig, mid, y+56, label, 7.3, INK, name == "Reference", "center")
    rule(fig, right, RIGHT, 511)
    text(fig, right, 585, "Off-fold percentile ranks · VM = VirTues-M2")
    text(fig, right, 596, "Grid adjacency cannot establish cell contact.")
    print(f"M8 | {len(ids)}-tile example | 1164 tiles / 83 components / 23 patients | "
          "4 regional error rates matched")



def real_contrasts():
    all_rows = read("m8_biological_contrasts.csv")
    real = all_rows[all_rows.replicate == 0].copy()
    assert len(real) == 252 and real.unit.eq("patient").all()
    assert not real[["significant_opposite", "sharp_endpoints"]].any().any()
    assert real.holm_m.eq(7).all()
    assert real.loc[real.model == "morph_center", "supervision"].eq("supervised_morph_control").all()
    assert real.loc[real.model == "morph_center", "score_validation"].eq("non_nested_oof").all()
    np.testing.assert_allclose(real.L_A-real.U_B, real.delta_min, atol=1e-12)
    np.testing.assert_allclose(real.U_A-real.L_B, real.delta_max, atol=1e-12)
    real["both_signs"] = ((real.attained_low < -1e-8) & (real.attained_high > 1e-8) &
                          real.stage1_status.eq("strict_opposite_ni"))
    assert real.both_signs.all() and (real.delta_min <= real.attained_low+1e-8).all()
    assert (real.delta_max >= real.attained_high-1e-8).all()
    ref = real.p_true_holm < .05
    proxy = real.p_pred_holm < .05
    assert (real.type_I_vs_reference == (~ref & proxy)).all()
    assert (real.type_II_vs_reference == (ref & ~proxy)).all()
    checks = read("m8_verification_checks.csv")
    assert checks.passed.all()
    cohort = real[real.design == "cohort"].set_index(
        ["contrast", "graph", "estimand", "model", "rule"], verify_integrity=True)
    haist = cohort.xs((ANN, "D", "top_k"), level=("graph", "estimand", "rule"))
    tumor = haist.loc[[(k, "projected_T") for k in HAIST]]
    crc = cohort.xs((CRC, "projected_T"), level=("contrast", "model"))
    assert (crc.n_A == 25).all() and (crc.n_B == 21).all()
    assert crc.scope.eq("cross_cohort_site_and_assay_confounded").all()
    assert crc.xs("youden_z", level="rule").supervision.eq("patient_OOF_trained").all()
    return real, haist, tumor, crc


def site_means(bounds, haist):
    """M8 combines adjacent and benign nodes in arm B. Recover the separate adjacent site
    from the same 8–20 µm top-k fields, and reproduce every M8 arm before plotting it.
    """
    models = ["vm_CD3", "projected_T", "actual_T"]
    df = bounds[(bounds.study == "Haist") & bounds.model.isin(models)]
    assert df.field.nunique() == 452 and df.patient.nunique() == 66

    def arm(sites):
        p = patient_aggregate(df[df.site.isin(sites)], ["D_true", "D_pred"], group_cols=["model"])
        result = p.groupby("model")[["D_true", "D_pred"]].mean().loc[models]
        return result, p.patient.nunique()

    values, ns = zip(*(arm([site]) for site in SITES))
    for contrast, (A, B) in zip(HAIST, [([3], [0]), ([2], [0]), ([2, 3], [0, 1])]):
        r = haist.loc[contrast].loc[models]
        for name, idx in zip(("A", "B"), [A, B]):
            val, n = arm([SITES[j] for j in idx])
            assert (r["n_"+name] == n).all()
            np.testing.assert_allclose(val, r[[f"theta_{name}_true", f"theta_{name}_pred"]], atol=1e-12)
    # Use the M8 arm means directly for the three individually reported sites.
    series = []
    for arm_id in [(HAIST[0], "B"), None, (HAIST[1], "A"), (HAIST[0], "A")]:
        if arm_id is None:
            series.append([values[1].D_true.iloc[0], *values[1].D_pred])
        else:
            contrast, label = arm_id
            r = haist.loc[contrast].loc[models]
            series.append([r[f"theta_{label}_true"].iloc[0], *r[f"theta_{label}_pred"]])
    return 100*np.array(series).T, ns


def anatomy(fig, bounds, haist, tumor):
    x = FOUR[0]
    data, ns = site_means(bounds, haist)
    title(fig, x, 643, "i", "Haist · head and neck anatomy")
    text(fig, x, 661, f"{int(tumor.n_pt.max())} patients · 8–20 µm · oracle top-k")
    ax = axes(fig, x+28, 704, COL-29, 146)
    ax.set(xlim=(-.35, 3.35), ylim=(-6.65, 5.2), yticks=np.arange(-6, 5, 2),
           ylabel="Mean mixing D (pp)")
    ax.grid(axis="y")
    ax.axhline(0, lw=.85, color=MIST, ls=(0, (3, 2)))
    ax.set_xticks(range(4), [f"{name}\n({n})" for name, n in
                             zip(["Benign LN", "Met.-adj. LN", "Met. LN", "PT"], ns)])
    ax.tick_params(axis="x", length=0, pad=4)
    for i, (label, color, mark) in enumerate([("Reference", BLUE, "o"), ("VirTues-M2", RED, "D"),
                                              ("HistoPlexer", GOLD, "s"), ("Measured CD3", JADE, "^")]):
        key(fig, x+96*(i % 2), 678+13*(i//2), mark, color, label)
        ax.plot(np.arange(4)+(-.052, .01, .01, .055)[i], data[i], marker=mark, color=color,
                ms=5.8, markeredgecolor=WHITE, markeredgewidth=.55, lw=1.45 if i == 0 else 1.1,
                ls="--" if i == 3 else "-", zorder=5 if i == 0 else 3)
    for dx, lab in [(0, "Contrast"), (102, "Ref. (pp)"), (145, PH), (COL, "HistoPlexer")]:
        text(fig, x+dx, 888, lab, 7.4, INK, True, "left" if dx == 0 else "right")
    rule(fig, x, x+COL, 895)
    for i, (label, r) in enumerate(zip(["PT − benign LN", "Met. − benign LN", "Tumor − tumor-free"],
                                       tumor.itertuples())):
        y = 904+13*i
        text(fig, x, y, label, 7.3)
        text(fig, x+102, y, signed(100*r.delta_true), 7.5, BLUE, True, "right")
        text(fig, x+145, y, f"{r.p_true_holm:.3f}", 7.4, GREY, ha="right")
        text(fig, x+COL, y, signed(100*r.delta_pred), 7.5, RED if r.sign_reversal else GREY,
             r.sign_reversal, "right")
    text(fig, x, 947, "Sites share patients. PT = primary tumor.")
    text(fig, x, 960, "Tumor combines PT and metastatic lymph nodes (LN).")


def crc_inversions(fig, crc):
    x = FOUR[1]
    title(fig, x, 643, "j", "CRC · HistoPlexer sign reversals")
    text(fig, x, 661, "Schürch front (25 patients) − Orion bulk (21 patients)")
    key(fig, x, 678, "o", BLUE, "Reference")
    text(fig, x+95, 678, f"{PH} for reference contrasts")
    key(fig, x, 691, "D", RED, "OOF youden_z")
    key(fig, x+95, 691, "s", GOLD, "Oracle top-k")
    ax = axes(fig, x+1, 704, COL-2, 146)
    ax.set(xlim=(-10.4, 18.4), ylim=(0, 3), yticks=[], xticks=np.arange(-10, 16, 5),
           xlabel="Schürch minus Orion (pp)")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=MIST, lw=.9, ls=(0, (3, 2)))
    labels = ["D  ·  8–20 µm", "D  ·  0–20 µm", "mSIGHT Δ  ·  0–20 µm"]
    for i, (ep, label) in enumerate(zip(ENDPOINTS, labels)):
        oof, top = (crc.loc[(*ep, method)] for method in ["youden_z", "top_k"])
        assert oof.sign_reversal and top.sign_reversal
        assert oof.delta_true == top.delta_true and oof.p_true_holm == top.p_true_holm
        true, pred, oracle = 100*np.array([oof.delta_true, oof.delta_pred, top.delta_pred])
        y = 2.32-i
        p = oof.p_true_holm
        p_label = f"{p:.3f}" if p >= .001 else rf"${p*1e4:.1f}\times10^{{-4}}$"
        ax.text(0, y+.47, label, size=7.7, color=INK, weight="bold",
                ha="left", va="center", transform=ax.get_yaxis_transform(),
                bbox=dict(fc=WHITE, ec="none", pad=1.0))
        ax.text(1, y+.47, f"{PH} = {p_label}", size=7.4, color=GREY, ha="right",
                va="center", transform=ax.get_yaxis_transform())
        for val, dy, marker, color in [(pred, .14, "D", RED), (oracle, -.14, "s", GOLD)]:
            ax.plot([val, true], [y+dy, y], lw=1.5, color=color, alpha=.68, zorder=2)
            ax.scatter(val, y+dy, marker=marker, s=35, color=color, ec=WHITE, lw=.55, zorder=3)
            ax.annotate(signed(val), (val, y+dy), xytext=(-6, 0), textcoords="offset points",
                        va="center", ha="right", size=7.6, weight="bold", color=RED if dy > 0 else GREY)
        ax.scatter(true, y, s=42, color=BLUE, ec=WHITE, lw=.65, zorder=4)
        ax.annotate(signed(true), (true, y), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", size=7.6, weight="bold", color=BLUE)
        if i < 2:
            ax.axhline(2-i, color=LINE, lw=.55, zorder=0)
    for i, (method, desc, digits) in enumerate([("youden_z", "Patient-OOF", 2), ("top_k", "Oracle top-k", 1)]):
        bias = crc.xs(method, level="rule").plugin_bias.abs()*100
        text(fig, x, 890+14*i, f"{desc} shift   {bias.min():.{digits}f}–{bias.max():.{digits}f} pp",
             8.1, RED if i == 0 else INK, True)
    text(fig, x, 921, "All three point estimates reverse sign under both rules.")
    low_p = crc[crc.index.get_level_values("rule").isin(["top_k", "youden_z"])].p_pred_holm.min()
    text(fig, x, 934, f"All six predictions have Holm P ≥ {low_p:.2f}.")
    text(fig, x, 947, "Cohort, sampling site and assay platform vary together.")
    text(fig, x, 960, "The comparison cannot isolate a front–bulk effect.")


def distortion(fig, real):
    x = FOUR[2]
    title(fig, x, 643, "k", "All 252 real contrast settings")
    text(fig, x, 661, "Per predictor · 7 contrasts × 3 endpoints × 3 rules")
    cols = ["sign_reversal", "type_I_vs_reference", "type_II_vs_reference", "both_signs"]
    counts = real.groupby("model")[cols].sum()
    assert real.groupby("model").size().eq(63).all()
    counts.loc["Total"] = counts.sum()
    totals = counts.loc["Total"].astype(int).tolist()
    assert totals == [74, 6, 74, 252]
    text(fig, x, 688, "Predictor", 7.6, INK, True)
    grid = x+67
    widths = np.array([36, 29, 29, COL-161])
    centers = grid+widths.cumsum()-widths/2
    for mid, label in zip(centers, ["Sign\nflip", "FP", "FN", "Stage 1\nNI"]):
        text(fig, mid, 687, label, 7.5, INK, True, "center")
    labels = [("vm_CD3", "VirTues-M2"), ("projected_T", "HistoPlexer"),
              ("actual_T", "Measured CD3"), ("morph_center", "Morphology"), ("Total", "All settings")]
    for i, (model, name) in enumerate(labels):
        y = 718+28*i+(6 if i == 4 else 0)
        denom = 252 if i == 4 else 63
        text(fig, x, y, name, 7.5, INK, i == 4)
        for j, (mid, w, value) in enumerate(zip(centers, widths, counts.loc[model])):
            color = [RED, GOLD, INDIGO, TEAL][j]
            alpha = .1+.85*(value/denom) if j < 3 else .17
            fig.add_artist(Rectangle(((mid-w/2+1)/W, 1-(y+12)/H), (w-2)/W, 24/H,
                                     transform=fig.transFigure, facecolor=color if value else MIST,
                                     alpha=alpha if i < 4 else .25, ec="none", zorder=2))
            label = str(int(value)) if j < 3 else f"{int(value)}/{denom}"
            text(fig, mid, y, label, 7.6 if j == 3 else 8.2, INK, i == 4 or j == 3, "center")
    rule(fig, x, x+COL, 817.5, MIST)
    text(fig, x, 863, "63 settings per predictor · categories overlap")
    text(fig, x, 879, f"{totals[0]}/252 point estimates reverse sign", 8.1, RED, True)
    text(fig, x, 895, "Against the reference Holm test (P < 0.05), there were")
    text(fig, x, 908, f"{totals[1]} false positives (FP) and {totals[2]} false negatives (FN).")
    text(fig, x, 921, "No pair had significant effects of opposite sign.")
    text(fig, x, 947, "The supervised morphology control used fits")
    text(fig, x, 960, "outside the current fold structure.")
    print(f"M8 | reversals={totals[0]}/252 | FP={totals[1]} | FN={totals[2]} | "
          f"both signs={totals[3]}/252 | significant opposite=0 | sharp=0")


def enclosures(fig, tumor, crc):
    x = FOUR[3]
    title(fig, x, 643, "l", "Stage 1 · contrast enclosures")
    text(fig, x, 661, r"HistoPlexer    $[L_A-U_B,\ U_A-L_B]$", 8.1)
    key(fig, x, 678, "s", GOLD, "Oracle top-k")
    key(fig, x+96, 678, "s", RED, "OOF youden_z")
    text(fig, x, 691, "Haist D at 8–20 µm (i) and CRC contrasts (j)")
    ax = axes(fig, x+58, 704, COL-60, 146)
    ax.set(xlim=(-105, 105), ylim=(-.5, 5.5), xticks=[-100, -50, 0, 50, 100], xlabel="Contrast (pp)")
    ax.set_yticks([5, 4, 3, 2, 1, 0], ["PT − benign", "Met. − benign", "Tumor − free",
                                              "CRC D 8–20", "CRC D 0–20", "CRC mSIGHT"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.axvline(0, color=INK, lw=.9, ls=(0, (3, 2)), zorder=3)
    ax.axhline(2.5, lw=.75, color=LINE)

    def interval(r, y, color):
        lo, hi = (r.L_A-r.U_B)*100, (r.U_A-r.L_B)*100
        attained = np.array([r.attained_low, r.attained_high])*100
        ax.hlines(y, lo, hi, color=color, lw=1.4, alpha=.85)
        ax.vlines([lo, hi], y-.135, y+.135, lw=1.15, color=GREY)
        ax.scatter(attained, [y]*2, s=16, facecolors=color, edgecolors=WHITE, lw=.35, zorder=4)

    for i, r in enumerate(tumor.itertuples()):
        interval(r, 5-i, GOLD)
    for i, ep in enumerate(ENDPOINTS):
        interval(crc.loc[(*ep, "youden_z")], 2-i+.18, RED)
        interval(crc.loc[(*ep, "top_k")], 2-i-.18, GOLD)
    text(fig, x, 890, "All 252 admit both signs", 8.2, TEAL, True)
    text(fig, x, 905, "Dots mark feasible values of opposite sign.")
    text(fig, x, 918, "Caps mark outer bounds. Open solver gaps leave")
    text(fig, x, 931, "the exact endpoints unknown in every setting.")
    text(fig, x, 947, "Figure 6 examines Stage 2 recovery with")
    text(fig, x, 960, "probability-sampled tissue verification.")


def build_fig4(graphs, bounds):
    fig = page()
    orion_story(fig, graphs)
    banner(fig, 309, 2, "CROSS-GRAPH, mSIGHT & 3-MODEL / MULTI-MARKER INVARIANCE", TEAL)
    audit_cells(fig)
    regions(fig)
    banner(fig, 616, 3, "REAL BIOLOGICAL & PATHOLOGICAL DOWNSTREAM CONTRAST INVERSIONS (M8)", RED)
    real, haist, tumor, crc = real_contrasts()
    anatomy(fig, bounds, haist, tumor)
    crc_inversions(fig, crc)
    distortion(fig, real)
    enclosures(fig, tumor, crc)
    return fig



def export(fig, stem, letters):
    overlaps = ms.audit_text_overlaps(fig)
    if overlaps:
        raise RuntimeError(f"{stem} has {len(overlaps)} text overlaps: {overlaps[:6]}")
    tags = "".join(t.get_text() for t in fig.texts if t.get_fontsize() == 11.5)
    assert tags == letters
    renderer = fig.canvas.get_renderer()
    for _, artist in ms._iter_visible_texts(fig):
        extent = artist.get_window_extent(renderer)
        if not fig.bbox.contains(*extent.p0) or not fig.bbox.contains(*extent.p1):
            raise ValueError(f"{stem} out of frame: {artist.get_text()}")
    assert fig.canvas.get_width_height() == (3720, 4080)
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", format=ext, facecolor=WHITE, dpi=300,
                    bbox_inches="tight", pad_inches=0.14)
    return len(overlaps)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    graphs = m5.load_graphs()
    bounds = read("m2_field_bounds.csv.gz")
    for build, data, name, letters in [
            (build_fig3, graphs[ANN], "NM_MainFig3_stability_morphotype", "abcdefghij"),
            (build_fig4, graphs, "NM_MainFig4_multigraph_contrasts", "abcdefghijkl")]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = build(data, bounds)
            try:
                count = export(fig, name, letters)
            finally:
                plt.close(fig)
        if caught:
            raise RuntimeError("\n".join(map(str, caught)))
        print(f"{name} | {len(letters)} panels | warnings={len(caught)} | "
              f"audit_text_overlaps(fig)={count} | 3720x4080 PNG | 12.4x13.6 in PDF", flush=True)


if __name__ == "__main__":
    main()

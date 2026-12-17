"""Nature Methods Figures 1–2. Fixed-size layouts in points from the upper left.

Use the archived field, patient and paired-draw results. Only the two illustrative
MILP witnesses are reconstructed, on the same registered Orion field as Fig. 1a.
"""
from __future__ import annotations

import main_fig_style as ms
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr
from certify_then_recover.stats_utils import RESULTS, STUDIES, patient_aggregate

SIZE = (12.4, 13.6)
W, H = (v * 72 for v in SIZE)
LEFT, RIGHT = 17, W - 17
OUT = RESULTS / "nature_figures"
P = ms.PAL
INK, SLATE, MIST = P["INK"], P["SLATE"], P["MIST"]
BLUE, TEAL, RED, GOLD, JADE = (P[k] for k in ("CERULEAN", "TEAL", "CORAL", "MARIGOLD", "JADE"))
PAPER, RULE, FOG = "#FFFFFF", P["HAIRLINE"], P["BG_TINT"]
COHORT = dict(zip(STUDIES, ("Orion", "Schürch", "Haist")))
MODELS = {"vm_CD3": "Virt. CD3", "projected_T": "HistoPlexer",
          "morph_center": "H&E morph", "actual_T": "Meas. CD3"}
MODES = ["worst_window", "size_aware", "total_error_window",
         "patient_pooled", "total_error_pooled"]
SHORT = ["Worst\nwindow", "Size-\naware", "Total\nwindow", "Patient\npool", "Total\npool"]
LONG = [s.replace("-\n", "-").replace("\n", " ") for s in SHORT]
POOL = MODES[-1]
L1 = "L1_joint"


def page():
    ms.set_editorial_style()
    # Separate regular and bold TrueType faces, also on systems with Helvetica TTC.
    plt.rcParams.update({
        "font.sans-serif": ["Arial", "DejaVu Sans"], "axes.labelsize": 8.2,
        "axes.titlesize": 9, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
        "legend.fontsize": 7.3, "axes.axisbelow": True, "pdf.fonttype": 42,
        "savefig.bbox": None, "figure.autolayout": False,
    })
    return plt.figure(figsize=SIZE, dpi=300, facecolor=PAPER)


def axes(fig, x0, y0, x1, y1, grid=None):
    ax = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])
    if grid:
        ax.grid(axis=grid)
    return ax


def label(fig, x, y, text, color=SLATE, size=7.6, bold=False, align="left"):
    return fig.text(x / W, 1 - y / H, text, va="center", ha=align, color=color,
                    fontsize=size, fontweight="bold" if bold else "normal")


def rule(fig, x, end, y, c=RULE, lw=.65, **kwargs):
    fig.add_artist(Line2D([x / W, end / W], [1 - y / H] * 2, color=c,
                          transform=fig.transFigure, lw=lw, **kwargs))


def key(fig, x, y, text, c, marker="o", *, line=False, hollow=False, size=7.4):
    rule(fig, x, x + 10, y, c, 1.45 if line or not marker else 0,
         marker=marker or "None", ms=4.8, mec=c, mew=.85, mfc=PAPER if hollow else c,
         markevery=[0] if marker and not line else [])
    if line and marker:
        rule(fig, x + 5, x + 5, y, c, marker=marker, ms=4.6, mew=0, markevery=[0])
    label(fig, x + (14 if line or not marker else 6), y, text, INK, size)


def chapter(fig, y, num, title, color, note=""):
    return


def title(fig, x, y, tag, text):
    label(fig, x, y - .6, tag, INK, 11.5, True)
    label(fig, x + 14, y, text, INK, 9.0, True)


def signed(v):
    return f"{v:+.3f}".replace("-", "−")


def slim_bar(fig, obj, box, ticks, *, horizontal=False):
    bar = fig.colorbar(obj, cax=axes(fig, *box), ticks=ticks,
                       orientation="horizontal" if horizontal else "vertical")
    bar.outline.set_edgecolor(RULE)
    bar.outline.set_linewidth(.55)
    bar.ax.tick_params(length=1.6, width=.55, pad=1.6, labelsize=7.2)
    return bar


def rows(ax, positions, names, limits):
    ax.set_yticks(positions, names)
    ax.set_ylim(*limits)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)


# Figure 1 -------------------------------------------------------------------

def storyboard(fig, vm):
    ow = ms.compute_orion_witnesses()
    t, g = ow.tissue, ow.tissue.graph
    assert t.field == "6d961049b5b6" and t.rgb.shape[0] == t.rgb.shape[1]
    assert (len(ow.y_true), ow.y_true.sum(), len(g.edges_u), ow.fp, ow.fn) == (35, 30, 90, 5, 5)
    assert len(ow.flipped_pred) == len(ow.flipped_min) == len(ow.flipped_max) == 10
    ref = vm.set_index("field").loc[t.field]
    np.testing.assert_allclose([ow.D_true, ow.D_pred, ow.L_dual, ow.U_dual],
                               [ref.D_true, ref.D_pred, ow.L_primal, ow.U_primal], atol=1e-9)
    np.testing.assert_allclose([ow.L_primal, ow.U_primal], [ref.inv_L_primal, ref.inv_U_primal])
    chapter(fig, 16, 1, "ORION CRC TISSUE REALITY: VIRTUAL STAINING REVERSES MIXING SIGN",
            RED, f"Field {t.field}   ·   35 cells   ·   90 edges   ·   8–20 µm")
    gaps = [10] * 5 + [3]
    side = (RIGHT - LEFT - sum(gaps)) / 7
    xs = LEFT + np.arange(7) * side + np.cumsum([0] + gaps)
    top, bottom = 66, 66 + side
    tile = [axes(fig, x, top, x + side, bottom) for x in xs]
    for x, tag, name in zip(xs, "abcdef", ["H&E", "Measured mIF", "Virtual CD3",
                                          "True graph", "Virtual graph", "Exact MILP witnesses"]):
        title(fig, x, 40, tag, name)
    for x in xs[:5]:
        label(fig, x + side + 5, (top + bottom) / 2, "›", MIST, 15, True, "center")
    label(fig, RIGHT, 40, "5 FP, 5 FN", TEAL, 8, True, "right")

    tile[0].imshow(t.rgb, origin="upper")
    for val, mk, c in [(1, "o", BLUE), (0, "s", GOLD)]:
        tile[0].scatter(*t.xy_px[ow.y_true == val].T, s=15, marker=mk, c=c,
                        edgecolor=PAPER, lw=.7)
    tile[1].imshow(ms.render_mif_composite(t.dna, t.cd3, t.cd20), origin="upper")
    plane = t.vm_cd3[0]
    lo, hi = np.percentile(plane, [2, 99])
    im = tile[2].imshow(plane, origin="upper", cmap=ms.CMAP_VM, vmin=lo, vmax=hi)
    tile[2].scatter(*t.xy_px.T, s=15, facecolors="none", edgecolor=PAPER, lw=.7)
    for ax, z, changes in zip(tile[3:],
                              (ow.y_true, ow.y_pred_vm, ow.witness_min, ow.witness_max),
                              (None, ow.flipped_pred, ow.flipped_min, ow.flipped_max)):
        ms.draw_spatial_graph_on_tissue(ax, t.rgb, t.xy_px, g.edges_u, g.edges_v, z,
                                        highlight_nodes=changes, node_size=15.5)
    names = ["30 T cells  ·  5 B cells", "DNA · CD3 · CD20", "VirTues-M2",
             f"D = {signed(ow.D_true)}", f"D = {signed(ow.D_pred)}",
             r"$y_{\min}$   " + signed(ow.L_primal), r"$y_{\max}$   " + signed(ow.U_primal)]
    for i, (ax, name, c) in enumerate(zip(tile, names, [SLATE, BLUE, RED, BLUE, RED, TEAL, TEAL])):
        ax.set(xticks=[], yticks=[], xlim=(-.5, t.rgb.shape[1] - .5), ylim=(t.rgb.shape[0] - .5, -.5))
        for sp in ax.spines.values():
            sp.set(visible=True, color=RULE, linewidth=.65)
        ms.add_tile_pill(ax, name, c, fontsize=8.2, height=.137)
        ms.add_scale_bar(ax, 20., t.mpp, color="white" if i < 2 else INK,
                         fontsize=6.2, bar_lw=1.8, pad_px=None, pad_frac=.045)
    mid = xs + side / 2
    key(fig, xs[0] + 12, 193, "T cell", BLUE)
    key(fig, xs[0] + 65, 193, "B cell", GOLD, "s")
    label(fig, mid[0], 205, "mIF centroids", align="center")
    for x, channel, c in zip([6, 42, 78], ["DNA", "CD3", "CD20"], ["#4DA6FF", "#22C580", "#FFB830"]):
        key(fig, xs[1] + x, 193, channel, c, "s", size=7.2)
    label(fig, mid[1], 205, "Measured channels", align="center")
    label(fig, xs[2], 192, "Score")
    slim_bar(fig, im, [xs[2]+24, 189, xs[2]+side-3, 195], [.3, .5, .7, .85], horizontal=True)
    for j, (head, sub, c) in enumerate([
            ("Mixed", "Teal edges join T and B", BLUE),
            ("Segregated", "10 red rings  ·  −20 pp", RED),
            ("Segregated", "Minimum feasible D", TEAL),
            ("Mixed", "Maximum feasible D", TEAL)], 3):
        label(fig, mid[j], 193, head, c, 8.1, True, "center")
        label(fig, mid[j], 205, sub, align="center")


def framework(fig):
    """Vector glyphs are schematic. The sign reversal uses the Orion example."""
    title(fig, LEFT, 249, "g", "Three ways to assess mixing")
    ax = axes(fig, LEFT, 264, 237, 581)
    ax.set(xlim=(0, 220), ylim=(317, 0))
    ax.set_axis_off()

    def txt(x, y, s, color=INK, size=7.7, bold=False, ha="left"):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center",
                fontweight="bold" if bold else "normal")

    def interval(x, end, y, c, dot=False):
        ax.plot([x, end], [y, y], lw=1.6, c=c)
        ax.vlines([x, end], y-4, y+4, color=c, lw=1.4)
        if dot:
            ax.scatter([(x+end)/2], [y], s=25, color=c, zorder=4)

    def network(x, y, c):
        pts = np.array([(0, 10), (12, 0), (25, 9), (7, 21), (23, 22)]) + [x, y]
        for a, b in [(0, 1), (0, 3), (1, 2), (1, 3), (2, 4), (2, 3), (3, 4)]:
            ax.plot(*pts[[a, b]].T, color=MIST, lw=.9)
        ax.scatter(*pts.T, s=22, c=[c, GOLD, c, c, GOLD], edgecolor=PAPER, lw=.6, zorder=4)

    ax.add_patch(Rectangle((0, 0), 220, 58, fc=P["CORAL_LT"], ec="none", alpha=.62))
    txt(8, 10, "Plug-in", RED, 8.9, True)
    txt(8, 27, r"H&E  →  $\hat y$  →  $D(\hat y)$", INK, 8.2)
    txt(8, 45, "One sign, no error bound", SLATE)
    ax.plot([118, 210], [31, 31], color=MIST, lw=1)
    ax.vlines(164, 25, 37, color=SLATE, lw=.9)
    ax.scatter([135, 193], [31, 31], c=[RED, BLUE], s=35, lw=.7, edgecolor=PAPER, zorder=4)
    ax.annotate("", xy=(135, 26), xytext=(193, 26),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.15, connectionstyle="arc3,rad=.44"))
    for x, s, col in [(135, "Virtual", RED), (164, "0", SLATE), (193, "True", BLUE)]:
        txt(x, 45, s, col, 7.4, True, "center")

    ax.add_patch(Rectangle((0, 64), 220, 76, fc=FOG, ec="none"))
    txt(8, 75, "Prior art", SLATE, 8.9, True)
    network(24, 87, SLATE)
    interval(91, 129, 98, MIST, True)
    for x, a, b in [(170, 88, 107), (181, 94, 101), (192, 86, 104)]:
        ax.plot([x, x], [a, b], c=MIST, lw=1)
        ax.scatter([x, x], [a, b], c=[BLUE, SLATE], s=13, zorder=3)
    for x, top, sub in [(37, "Graph bounds", "Topology"), (110, "Conformal", "Scalar target"),
                        (183, "HT / PPI", "Sampled units")]:
        txt(x, 118, top, INK, 7.6, True, "center")
        txt(x, 130, sub, SLATE, 7.3, False, "center")

    ax.add_patch(Rectangle((0, 146), 220, 171, fc=P["CERULEAN_LT"], ec="none", alpha=.63))
    txt(8, 158, "Certify-then-Recover", BLUE, 9.1, True)
    txt(8, 177, "Stage 1   Certify the sign", BLUE, 8.2, True)
    txt(8, 191, "Conformal error set → partial ID")
    txt(8, 204, "Stop if the interval excludes zero.")
    interval(163, 207, 190, BLUE)
    ax.vlines(181, 182, 198, color=INK, ls="--", lw=.85)
    txt(181, 206, "0", SLATE, 7.4, ha="center")
    ax.annotate("", xy=(185, 226), xytext=(185, 213),
                arrowprops=dict(arrowstyle="->", lw=1, color=TEAL))
    ax.plot([8, 143], [215, 215], color=RULE, lw=.8)
    txt(8, 227, "Stage 2   Recover if unresolved", TEAL, 8.2, True)
    txt(8, 241, "Sample whole ROIs · Graph-PPI")
    txt(8, 255, "Sharpened E_eb_opt e-CI")
    for row in range(2):
        for col in range(4):
            chosen = (row, col) in [(0, 1), (1, 3)]
            ax.add_patch(Rectangle((163+12*col, 230+10*row), 10, 8,
                                   fc=TEAL if chosen else PAPER, ec=TEAL, lw=.7))
    interval(175, 204, 257, TEAL, True)
    ax.add_patch(Rectangle((0, 269), 220, 48, fc=P["TEAL_LT"], ec="none"))
    txt(8, 279, "M10 Route A  ·  Joint α-split", TEAL, 8.3, True)
    txt(8, 293, r"Cohort stop at $\alpha_1/N$ per unit, fallback at $\alpha_2$.")
    txt(8, 306, r"Family-wise error $\leq\alpha_1+\alpha_2=0.05$.", SLATE)


def waterfall(fig, vm):
    title(fig, 249, 249, "h", "Exact error counts leave the mixing sign unresolved")
    n = len(vm)
    ni, margin, z2 = vm[["inv_non_id", "inv_sub05", "inv_z2"]].sum()
    assert (n, ni, margin, z2) == (686, 674, 634, 580)
    label(fig, 281, 270, f"{ni}/{n}  ({ni/n:.2%})", RED, 11, True)
    label(fig, 281, 283, "sign non-identifiable (NI)")
    for x, val, s in [(439, margin, "≥5 pp on both sides"), (541, z2, "|Z| ≥ 2 on both sides")]:
        label(fig, x, 270, str(val), BLUE, 10.4, True)
        label(fig, x, 283, s)
    key(fig, 281, 301, "Outer bounds", P["MIST_LT"], "")
    key(fig, 361, 301, "Witnesses", P["CORAL_MID"], "")
    key(fig, 440, 301, "Virtual CD3", RED, "")
    key(fig, 532, 301, "Measured mIF", BLUE)
    ax = axes(fig, 281, 315, 632, 552, "y")
    rank = np.arange(1, n + 1)
    ax.axhspan(-.05, .05, color=FOG)
    for kind, col in [("dual", P["MIST_LT"]), ("primal", P["CORAL_MID"])]:
        ax.vlines(rank, vm[f"inv_L_{kind}"], vm[f"inv_U_{kind}"], color=col,
                  lw=.48, alpha=.85 if kind == "dual" else .68, zorder=1)
    ax.axhline(0, color=INK, lw=.8, ls="--")
    ax.scatter(rank, vm.D_true, c=BLUE, ec=PAPER, lw=.18, alpha=.75, s=8.5, zorder=3)
    ax.plot(rank, vm.D_pred, color=RED, lw=1.65, zorder=4)
    idx = vm.index[vm.field == "6d961049b5b6"].item()
    pin = vm.loc[idx]
    x = idx + 1
    ax.vlines(x, pin.inv_L_dual, .59, colors=TEAL, lw=1, ls=":", zorder=5)
    ax.vlines(x, pin.inv_L_dual, pin.inv_U_dual, colors=TEAL, lw=2, zorder=6)
    ax.scatter([x, x], [pin.D_true, pin.D_pred], s=32, c=[BLUE, RED], ec=PAPER, lw=.85, zorder=7)
    ax.text(x, .628, "Orion 6d96 (a–f)", ha="center", va="center", color=TEAL,
            fontsize=7.8, fontweight="bold")
    ax.set(xlim=(-5, n + 6), xticks=[1, 100, 200, 300, 400, 500, 600, 686],
           ylim=(-.66, .70), yticks=np.arange(-.6, .61, .2),
           xlabel=r"Field rank by virtual $D(\hat y)$  ·  oracle top-$k$",
           ylabel=r"Mixing excess  $D = H - H_{\mathrm{mix}}$")


def matrix(fig, audit):
    title(fig, 648, 249, "i", "Non-identifiability across models")
    label(fig, 648, 269, "Equal patient weights  ·  95% bootstrap CIs")
    specs = [("inv_non_id", "Sign NI", RED, "o"), ("inv_sub05", "≥5 pp", GOLD, "D"),
             ("inv_z2", "|Z| ≥ 2", BLUE, "s")]
    for (name, s, c, mk), x in zip(specs, [652, 734, 810]):
        key(fig, x, 284, s, c, mk)
    label(fig, 648, 303, "Virtual CD3 by cohort", BLUE, 8, True)
    ax = axes(fig, 716, 315, RIGHT, 552, "x")
    levels = [("vm_CD3", st) for st in STUDIES] + [(m, "ALL") for m in MODELS]
    yp = [6.6, 5.6, 4.6, 3, 2, 1, 0]
    for i, (y, idx) in enumerate(zip(yp, levels)):
        r = audit.loc[idx]
        if i % 2:
            ax.axhspan(y-.47, y+.47, color=FOG, zorder=-1)
        for (name, _, c, mk), off in zip(specs, [.24, 0, -.24]):
            a, mu, b = 100 * r[[name+"_lo", name+"_pt", name+"_hi"]].to_numpy(float)
            ax.plot([a, b], [y+off]*2, lw=1.55, color=c, alpha=.8, solid_capstyle="round")
            ax.scatter(mu, y+off, marker=mk, s=24, c=c, ec=PAPER, lw=.55, zorder=3)
    ax.axhline(3.79, lw=.75, color=RULE)
    ax.text(-.425, 3.79, "All cohorts", transform=ax.get_yaxis_transform(), color=BLUE,
            va="center", fontsize=8, fontweight="bold")
    rows(ax, yp, list(COHORT.values()) + list(MODELS.values()), (-.52, 7.1))
    ax.set(xlim=(35, 104), xticks=[40, 60, 80, 100], xlabel="Fields with opposite signs (%)")


def reversals(fig, audit):
    title(fig, LEFT, 631, "j", "Directional sign reversals at oracle top-k")
    v = audit.loc["vm_CD3", "ALL"]
    assert (v.flip_mixed_to_seg, v.true_mixed_fields, v.flip_seg_to_mixed,
            v.true_seg_fields) == (236, 311, 81, 374)
    ratio = v.flip_mixed_to_seg_rate / v.flip_seg_to_mixed_rate
    label(fig, LEFT, 653, f"{ratio:.2f}×", RED, 12, True)
    label(fig, 57, 653, "as frequent from mixed to segregated", INK, 8, True)
    key(fig, 21, 672, "Segregated → mixed", BLUE, "s")
    key(fig, 148, 672, "Mixed → segregated", RED)
    ax = axes(fig, 73, 689, 266, 928, "x")
    yp = np.arange(4)[::-1]
    for i, (y, model) in enumerate(zip(yp, MODELS)):
        r = audit.loc[model, "ALL"]
        a, b = 100 * r.flip_seg_to_mixed_rate, 100 * r.flip_mixed_to_seg_rate
        if i == 0:
            ax.axhspan(y-.45, y+.45, color=P["CORAL_LT"], alpha=.62, zorder=-1)
        ax.axhline(y, color=RULE, lw=.65, zorder=0)
        # Separate the two almost equal measured-CD3 rates without shifting either x value.
        dy = .068 if b - a < 4 else 0
        ax.plot([a, b], [y+dy, y-dy], lw=3.5 if not i else 2.5, solid_capstyle="round",
                color=P["CORAL_MID"] if not i else P["MIST_LT"])
        for x, count, den, c, mk, off in [(a, r.flip_seg_to_mixed, r.true_seg_fields, BLUE, "s", -4.5),
                                          (b, r.flip_mixed_to_seg, r.true_mixed_fields, RED, "o", 4.5)]:
            ax.scatter(x, y + (dy if off < 0 else -dy), s=47, c=c, ec=PAPER, lw=.8,
                       marker=mk, zorder=4)
            align = "left" if off > 0 else "right"
            ax.text(x+off, y, f"{x:.1f}%", color=c, fontweight="bold", fontsize=8.2,
                    ha=align, va="center")
            ax.text(x+off, y-.22, f"{count:.0f}/{den:.0f}", color=SLATE, fontsize=7.4,
                    ha=align, va="center")
    rows(ax, yp, list(MODELS.values()), (-.52, 3.5))
    ax.set(xlim=(-2, 101), xticks=[0, 25, 50, 75, 100], xlabel="Reversals within each true sign (%)")
    label(fig, LEFT, 964, "685 nonzero reference fields  ·  1 field at zero", SLATE, 7.4)


def homophily(fig, fields, audit):
    title(fig, 285, 631, "k", "Errors shift mixing toward apparent homophily")
    label(fig, 285, 650, "Fields averaged within cores, then within patients")
    key(fig, 289, 665, "Patient", MIST)
    key(fig, 354, 665, "Mean and 95% CI", SLATE, line=True)
    key(fig, 468, 665, "Dual check", SLATE, "D", hollow=True)
    label(fig, 285, 683, "Virtual CD3", BLUE, 7.8, True)
    label(fig, 450, 683, "← More segregated", RED, 7.6, True, "center")
    label(fig, 582, 683, r"Mean ($P_{\rm H}$)", INK, 8.1, True, "center")
    q = patient_aggregate(fields.dropna(subset=["Q_diff"]), ["Q_diff"], group_cols=["study", "model"])
    ax = axes(fig, 354, 692, 541, 928, "x")
    ax.axvspan(-.86, 0, color=P["CORAL_LT"], alpha=.48, zorder=0)
    ax.axvline(0, color=SLATE, ls="--", lw=.85)
    yp = [6.6, 5.6, 4.6, 3, 2, 1, 0]
    rng = np.random.default_rng(3901)
    specs = [("vm_CD3", st, COHORT[st], ms.COHORT_PAL[st]) for st in STUDIES]
    specs += [(m, "ALL", name, ms.MODEL_PAL[m]) for m, name in MODELS.items()]
    names = []
    for y, (model, study, name, c) in zip(yp, specs):
        r = audit.loc[model, study]
        values = q[(q.model == model) & ((q.study == study) | (study == "ALL"))].Q_diff.to_numpy()
        assert len(values) == r.Q_diff_n_pt and np.isclose(values.mean(), r.Q_diff_pt)
        names.append(f"{name} ({len(values)})")
        ms.draw_raincloud_h(ax, y, values, c, height=.35, rng=rng, dot_size=9,
                            mean_ci=(r.Q_diff_pt, r.Q_diff_lo, r.Q_diff_hi),
                            diamond_x=r.Q_diff_dual_pt)
        # Only the three virtual-CD3 cohort tests have Holm-adjusted values.
        p = r.Q_diff_p_holm if study != "ALL" else r.Q_diff_p_flip
        p_text = f"{p:.3f}" if p >= .001 else f"{p:.5f}"
        ax.text(1.22, y, f"{signed(r.Q_diff_pt)}  ({p_text})", transform=ax.get_yaxis_transform(),
                ha="center", va="center", color=INK, fontsize=7.5)
    ax.axhline(3.82, color=RULE, lw=.8)
    for x, txt, ha in [(-.37, "All cohorts", "left"), (1.22, "Mean (P)", "center")]:
        ax.text(x, 3.82, txt, transform=ax.get_yaxis_transform(), ha=ha, va="center",
                fontsize=7.8, color=BLUE if x < 0 else INK, fontweight="bold")
    rows(ax, yp, names, (-.48, 7.1))
    ax.set(xlim=(-.86, .93), xticks=[-.8, -.4, 0, .4, .8],
           xlabel=r"Forward shift  $Q_{\rm obs}-Q_{\rm perm}$")
    label(fig, 285, 964, r"Sign-flip tests  ·  $P_{\rm H}$ Holm-adjusted by cohort  ·  pooled $P$ unadjusted", size=7.4)


def scaling(fig, patients):
    s = patients.query("model == 'vm_CD3' and weight_scheme == 'core_nested'")
    many = s[s.n_fields >= 8]
    assert (len(s), len(many), many.pt_non_id.sum(), s.n_fields.max()) == (112, 36, 36, 30)
    title(fig, 634, 631, "l", "Proposition 1   Pooling need not narrow bounds")
    label(fig, 634, 651, f"≥8 fields    {many.inflation_vs_iid.mean():.2f}× wider   ·   36/36 NI", RED, 8.5, True)
    label(fig, 634, 665, f"All 112 patients    {s.inflation_vs_iid.mean():.2f}× wider on average")
    key(fig, 635, 683, r"Outer $W_{\rm dual}$", RED, line=True)
    key(fig, 716, 683, r"Witness $W_{\rm primal}$", BLUE, "s", line=True)
    key(fig, 813, 683, r"$1/\sqrt{F_p}$", TEAL, "^", line=True)
    ax = axes(fig, 662, 695, RIGHT-2, 928, "y")
    ax.set_xscale("log", base=2)
    ax.axvspan(8, 33, color=FOG, zorder=0)
    binned = s.groupby(pd.cut(s.n_fields, [0, 1, 3, 7, 30]), observed=True)
    x = binned.n_fields.mean()
    ax.fill_between(x, binned.W_p_iid_hypothetical.mean(), binned.W_p_dual.mean(),
                    color=P["CORAL_LT"], alpha=.7)
    for col, c, fmt, msiz in [("W_p_dual", RED, "o-", 6), ("W_p_primal", BLUE, "s--", 4),
                              ("W_p_iid_hypothetical", TEAL, "^-", 5)]:
        ax.scatter(s.n_fields, s[col], s=13, color=c, alpha=.23, edgecolors="none", zorder=1)
        ax.errorbar(x, binned[col].mean(), yerr=1.96*binned[col].sem(), fmt=fmt, color=c,
                    lw=1.55, elinewidth=1, capsize=2.1, ms=msiz, mec=PAPER, mew=.65, zorder=4)
    xt = [1, 2, 4, 8, 16, 30]
    ax.set_xticks(xt, [str(n) for n in xt])
    ax.minorticks_off()
    ax.set(yticks=np.linspace(0, 1, 6), xlim=(.92, 33), ylim=(-.026, 1.03), xlabel=r"Fields per patient  $F_p$  (log$_2$ scale)",
           ylabel=r"Patient identification width  $W_p$")
    label(fig, 634, 964, "Means ± 1.96 s.e. in groups of 1, 2–3, 4–7 and ≥8 fields", size=7.4)


def build_fig1():
    fields = pd.read_csv(RESULTS / "m2_field_bounds.csv.gz")
    audit = pd.read_csv(RESULTS / "m2_audit_summary.csv").set_index(["model", "study"])
    patients = pd.read_csv(RESULTS / "m2_patient_scaling.csv")
    vm = fields[fields.model == "vm_CD3"].sort_values("D_pred").reset_index(drop=True)
    fig = page()
    storyboard(fig, vm)
    chapter(fig, 225, 2, "CERTIFY-THEN-RECOVER FRAMEWORK & 686-FIELD PARTIAL-ID PROOF", BLUE,
            "Inverse analysis   ·   exact FP and FN counts")
    framework(fig)
    waterfall(fig, vm)
    matrix(fig, audit)
    chapter(fig, 607, 3, "ILLUSORY HOMOPHILY MECHANISM & PROPOSITION 1 NON-CONTRACTION", TEAL,
            "Forward errors and patient-level bounds")
    reversals(fig, audit)
    homophily(fig, fields, audit)
    scaling(fig, patients)
    return fig


# Figure 2, Chapter 1 --------------------------------------------------------

def radii(fig, r):
    title(fig, LEFT, 40, "a", "Minimum flips to lose the sign or margin")
    band = r[r.abs_D_ge_05 == 1]
    assert (len(r), r.r_zero_exact.sum(), len(band)) == (686, 680, 370)
    label(fig, LEFT, 57, f"Sign radius   {r.r_zero_exact.sum()}/{len(r)} exact   ·   median {r.r_zero.median():.0f}",
          INK, 8, True)
    label(fig, LEFT, 70, "Six brackets use their upper limit for the bars and CDF.")
    ax = axes(fig, 45, 82, 245, 225, "y")
    bins = np.arange(1, 11)
    pct = np.bincount(np.minimum(r.r_zero.to_numpy(int), 10), minlength=11)[1:] * 100/len(r)
    ax.bar(bins, pct, width=.55, color=P["CERULEAN_LT"], ec=BLUE, lw=.85, zorder=2)
    for data, col, c, fmt in [(band, "r_band05", GOLD, "^--"), (r, "r_zero", RED, "o-")]:
        cdf = [100*(data[col] <= i).mean() for i in bins]
        ax.plot(bins, cdf, fmt, lw=1.5, ms=4.1, color=c, mew=.45, mec=PAPER, zorder=4)
    ax.text(10.4, 107.8, r"Band CDF   $r_*^{\rm band}(0.05)$   ·   370 fields",
            ha="right", va="center", color="#A8660D", fontsize=7.6, weight="bold")
    ax.annotate(r"Sign CDF   $r_*(0)$", xy=(8, 97), xytext=(7.9, 74), ha="center",
                fontsize=7.9, weight="bold", color=RED,
                arrowprops=dict(arrowstyle="-", lw=.85, color=RED))
    ax.annotate(f"{pct[0]:.1f}% flip in one cell", xy=(1.1, pct[0]-1), xytext=(3.25, 46),
                color=BLUE, va="center", fontsize=8.6, weight="bold",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=.8))
    label2 = f"{(r.r_zero==1).sum()}/686 fields  ·  {pct[:2].sum():.1f}% in ≤2"
    ax.text(3.25, 34, label2, fontsize=7.5, color=SLATE)
    ax.set_xticks(bins, list(map(str, bins[:-1])) + ["10+"])
    ax.set(ylim=(0, 115), xlim=(.35, 10.7), yticks=[0, 20, 40, 60, 80, 100],
           ylabel="Field frequency or cumulative share (%)",
           xlabel="Cell flips  ·  only bars pool ≥10")


def fragility(fig, r):
    title(fig, 263, 40, "b", "Relative radius rises with signal magnitude")
    x = r.D.abs().to_numpy()
    y = (100*r.r_zero/r.n).to_numpy()
    lower = (100*r.r_zero_lb/r.n).to_numpy()
    rho = spearmanr(x, y).statistic
    nlo, nhi = (y <= 10).sum(), (lower <= 10).sum()
    label(fig, 263, 57, f"Spearman ρ = {rho:+.2f}   ·   {nlo}–{nhi}/686 fields at ≤10%", BLUE, 8, True)
    label(fig, 263, 70, "Six vertical ranges mark unresolved radii.")
    label(fig, 545, 70, "Cells (n)", INK, 7.5, True, "right")
    ax = axes(fig, 293, 82, 501, 225, "both")
    xx, yy = np.meshgrid(np.linspace(0, .63, 145), np.linspace(0, 30, 110))
    kde = gaussian_kde(np.vstack([x, y]))
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contour(xx, yy, zz, levels=zz.max()*np.array([.055, .16, .35, .62, .85]),
               colors=[TEAL], alpha=.58, linewidths=.7)
    ax.axhline(5, color=RED, lw=.8, ls="--")
    points = ax.scatter(x, y, c=r.n, s=13, cmap=ms.CMAP_SEQ_TEAL, vmin=4, vmax=192,
                        ec=SLATE, lw=.22, alpha=.88, zorder=3, clip_on=False)
    gap = lower < y
    ax.vlines(x[gap], lower[gap], y[gap], lw=1.1, colors=GOLD, zorder=4)
    ax.scatter(x[gap], lower[gap], c=PAPER, ec=GOLD, lw=.9, s=11, zorder=5)
    slim_bar(fig, points, [512, 82, 518, 225], [4, 50, 100, 150, 192])
    ax.text(.605, 6.2, "5% budget", ha="right", color=RED, fontsize=7.6, weight="bold")
    ax.set(xlim=(0, .63), xticks=[0, .15, .30, .45, .60], ylim=(-.5, 30.5),
           yticks=np.arange(0, 31, 5), xlabel=r"Virtual mixing magnitude  $|D(\hat y)|$",
           ylabel=r"Relative sign radius  $r_*(0)/n$  (%)")
    assert (nlo, nhi) == (606, 608) and (r.n.min(), r.n.max()) == (4, 192)
    assert ax.get_xlim()[0] <= x.min() <= x.max() <= ax.get_xlim()[1]
    assert ax.get_ylim()[0] <= lower.min() <= y.max() <= ax.get_ylim()[1]


def phase(fig, phase_table, audit):
    title(fig, 557, 40, "c", "Sign certification rises steeply near perfect accuracy")
    label(fig, 557, 57, "Only fields allowing at least one error (B ≥ 1)   ·   686 to 178 eligible", INK, 7.9)
    key(fig, 561, 70, "All eligible fields", RED, line=True)
    for x, st in zip([670, 742, 818], STUDIES):
        key(fig, x, 70, COHORT[st], ms.COHORT_PAL[st], "")
    a = 100 * audit[(audit.model == "vm_CD3") & (audit.study != "ALL")].accuracy_pt
    meas = 100 * audit[(audit.model == "actual_T") & (audit.study == "ALL")].accuracy_pt.item()
    ax = axes(fig, 587, 82, RIGHT, 225, "y")
    ax.axvspan(a.min(), a.max(), color=P["CORAL_LT"], alpha=.86, lw=0)
    ax.axvline(meas, color=JADE, lw=1.25, ls=":")
    ax.text((a.min()+a.max())/2, 87, f"Virt. CD3\n{a.min():.1f}–{a.max():.1f}%", color=RED,
            fontsize=7.5, ha="center", va="center", weight="bold", linespacing=1.32)
    ax.text(meas-1.05, 87, f"Meas. CD3\n{meas:.1f}%", color=JADE,
            fontsize=7.5, ha="right", va="center", weight="bold", linespacing=1.32)
    ph = phase_table[phase_table.source == "vm_CD3"].sort_values("accuracy")
    for st, ls in zip(STUDIES, ["--", "-.", ":"]):
        sub = ph[ph.scope == st]
        ax.plot(100*sub.accuracy, 100*sub.cert_zero_nontriv_rate, color=ms.COHORT_PAL[st],
                lw=1.3, ls=ls, zorder=2)
    all_fields = ph[ph.scope == "all_cohorts"].copy()
    all_fields.index = (100*all_fields.accuracy).round().astype(int)
    low, high = 100*all_fields.cert_zero_nontriv_rate, 100*all_fields.cert_zero_ub_nontriv_rate
    ax.fill_between(all_fields.index, low, high, color=RED, alpha=.32, lw=0)
    ax.plot(all_fields.index, low, "o-", lw=2.2, color=RED, ms=5.4, mec=PAPER, mew=.65, zorder=4)
    for acc, pos in [(90, (83.6, 15)), (95, (86.4, 33)), (97, (87.1, 54)), (99, (94.2, 77.5))]:
        row = all_fields.loc[acc]
        lo, hi = int(row.cert_zero_nontriv_count), int(row.cert_zero_ub_nontriv_count)
        count = str(lo) if lo == hi else f"{lo}–{hi}"
        ax.annotate(f"{count}/{int(row.n_nontriv_B_ge_1)}", xy=(acc, low.loc[acc]), xytext=pos,
                    color=RED, fontsize=7.7, weight="bold", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", lw=.8, color=RED, shrinkB=3), zorder=5)
    ax.set(xlim=(65.9, 100.25), xticks=[70, 75, 80, 85, 90, 95, 97, 99],
           ylim=(-3.5, 104), yticks=np.arange(0, 101, 20), ylabel="Sign-certified fields (%)",
           xlabel="Assumed single-cell accuracy (%)  ·  oracle top-k references")


# Figure 2, Chapter 2 --------------------------------------------------------

def coverage_map(fig, summary, pts):
    title(fig, LEFT, 296, "d", "Empirical patient coverage of conformal sets")
    select = summary[(summary.tier == L1) & (
        ((summary.model == "vm_CD3") & (summary.rule == "youden_z")) |
        ((summary.model == "projected_T") & (summary.rule == "half_count")) |
        ((summary.model == "actual_T") & (summary.rule == "youden_raw")))]
    order = [(m, st) for m in ("vm_CD3", "projected_T", "actual_T") for st in STUDIES]
    table = select.pivot(index=["model", "study"], columns="budget_mode", values="cov_set_pt")
    matrix = table.reindex(index=order, columns=MODES).to_numpy()
    valid = matrix[np.isfinite(matrix)]
    low = (valid < .9-1e-12).sum()
    low_all = (summary.cov_set_pt < .9-1e-12).sum()
    assert (low, len(valid), low_all, len(summary)) == (2, 39, 49, 444)
    label(fig, LEFT, 313, f"L1 shown    {low}/{len(valid)} <90%   ·   minimum {valid.min():.0%}", INK, 8, True)
    label(fig, LEFT, 326, f"All settings    {low_all}/{len(summary)} <90%   ·   minimum {summary.cov_set_pt.min():.0%}")
    ax = axes(fig, 100, 339, 249, 477)
    cmap = ms.CMAP_COV.with_extremes(bad=FOG)
    im = ax.imshow(matrix, cmap=cmap, norm=ms.cov_norm(), aspect="auto", interpolation="nearest")
    for (i, j), val in np.ndenumerate(matrix):
        c = MIST if np.isnan(val) else PAPER if val > .965 else INK
        ax.text(j, i, "–" if np.isnan(val) else f"{val:.0%}", ha="center", va="center",
                color=c, fontsize=7.5, weight="bold" if val < .90 else "normal")
    for y in np.arange(.5, 8.6, 1):
        ax.axhline(y, color=PAPER, lw=2.1 if y in (2.5, 5.5) else .55)
    for x in np.arange(.5, 4, 1):
        ax.axvline(x, color=PAPER, lw=.6)
    ax.set_xticks(np.arange(5), SHORT)
    ax.set_yticks(np.arange(9), [f"{COHORT[st]} · {MODELS[m]}" for m, st in order])
    ax.tick_params(length=0, labelsize=7.2, pad=4)
    for sp in ax.spines.values():
        sp.set(visible=True, color=RULE, linewidth=.65)
    bar = slim_bar(fig, im, [255, 339, 261, 477], [.65, .8, .9, .95, 1.])
    bar.set_ticklabels(["65%", "80%", "90%", "95%", "100%"])
    virtual = pts[pts.model == "vm_CD3"]
    n = len(virtual[["study", "patient"]].drop_duplicates())
    assert n == 112 and virtual.certified.sum() == 0
    label(fig, LEFT, 509, f"0/{n} virtual-CD3 patients certified", RED, 7.9, True)
    label(fig, 286, 509, "–  Not evaluated", align="right", size=7.3)


def measured_certificate(fig, pts):
    title(fig, 302, 296, "e", "The sole measured-CD3 certificate was false")
    orion = pts.query("study == 'Orion' and model == 'actual_T' and rule == 'youden_raw'")
    sub = orion[(orion.tier == "L0_solo") & (orion.budget_mode == POOL)].sort_values("D_true")
    sub = sub.reset_index(drop=True)
    fc = sub.loc[sub.false_cert.eq(1)].squeeze()
    assert pts.certified.sum() == pts.false_cert.sum() == 1
    assert (len(sub), fc.patient, fc.n_cells, fc.n_correct, fc.btot_frac) == (21, "093ea99440f7", 7, 6, 0)
    assert sub.iloc[3].L_dual == sub.iloc[3].U_dual == 0
    label(fig, 302, 313, f"1/1 FALSE   ·   {fc.patient}   ·   7 cells, 6 correct", RED, 8, True)
    label(fig, 302, 326, r"$B_{\rm tot}=0$" + f"   ·   True D = {signed(fc.D_true)}   ·   Certified D = {signed(fc.L_dual)}")
    key(fig, 305, 340, "Outer", P["MIST_LT"], "")
    key(fig, 356, 340, "Witness", GOLD, "")
    key(fig, 426, 340, "True D", BLUE)
    key(fig, 482, 340, "False certificate", RED, "s")
    ax = axes(fig, 334, 350, 568, 482, "x")
    ax.axvline(0, lw=.85, ls="--", c=SLATE)
    for i, row in sub.iterrows():
        y = i + 1
        if row.false_cert:
            ax.axhspan(y-.43, y+.43, color=P["CORAL_LT"], lw=0)
            ax.plot([row.D_true, row.L_dual], [y]*2, color=RED, lw=.85, ls=":")
            ax.scatter(row.L_dual, y, s=32, marker="s", color=RED, ec=PAPER, lw=.5, zorder=6)
        elif row.width < 1e-8:
            ax.scatter(row.L_dual, y, s=27, marker="D", color=GOLD, ec=INK, lw=.6, zorder=6)
            ax.text(.10, y, f"Pinned-zero (Pt {y})", color="#995C0C", fontsize=7.2,
                    ha="left", va="center", weight="bold")
        else:
            ax.hlines(y, row.L_dual, row.U_dual, color=P["MIST_LT"], lw=3.65, zorder=2)
            ax.hlines(y, row.L_primal, row.U_primal, color=GOLD, lw=1.4, zorder=3)
        ax.scatter(row.D_true, y, s=17, color=BLUE, ec=PAPER, lw=.5, zorder=5)
    ax.set_yticks([1, 3, 6, 11, 16, 21], ["Pt 1", "Pt 3", "Pt 6", "Pt 11", "Pt 16", "Pt 21"])
    ax.set(ylim=(.28, 21.72), xlim=(-.61, 1.045), xticks=[-.5, -.25, 0, .25, .5, .75, 1],
           xlabel=r"Orion patients ranked by true $D_p$  ·  L0 total-error pool")


def lp_bounds(fig, summary, tiers):
    title(fig, 585, 296, "f", "LP outer bounds and feasible witness widths")
    real = summary.query("study == 'Orion' and model == 'actual_T' and rule == 'youden_raw'")
    budget = real[real.tier == "L0_solo"].set_index("budget_mode").med_Btot_frac
    a, b = budget.loc["patient_pooled"], budget.loc[POOL]
    label(fig, 585, 313, f"Orion measured CD3   ·   L0 median budget {a:.0%} → {b:.0%}   ({a/b:.2f}× cut)", INK, 8, True)
    sim = tiers[tiers.model == "sim_98_iid"]
    window = sim[(sim.tier == L1) & sim.budget_mode.isin(MODES[:3])]
    ratio = window.mean_width_pt / window.mean_primal_width_pt
    label(fig, 585, 326, f"98% i.i.d.   ·   One draw   ·   Window ratios {ratio.min():.2f}–{ratio.max():.2f}×")
    key(fig, 590, 340, "Witness", SLATE, hollow=True)
    key(fig, 653, 340, "Outer", SLATE)
    label(fig, 711, 340, "L1 ratio = outer / witness", size=7.4)
    ax = axes(fig, 659, 350, RIGHT, 482, "x")
    positions = [10, 9, 8, 7, 6, 4.3, 3.3, 2.3, 1.3, .3]
    for j, (data, c) in enumerate([(real, GOLD), (sim, TEAL)]):
        sel = data[data.tier == L1].set_index("budget_mode").loc[MODES]
        for i, (_, r) in enumerate(sel.iterrows()):
            y = positions[j*5+i]
            wp, wd = r.mean_primal_width_pt, r.mean_width_pt
            ax.hlines(y, 0, wp, lw=1.1, color=RULE)
            ax.hlines(y, wp, wd, lw=2.45, color=c, alpha=.6)
            ax.scatter(wp, y, s=21, c=PAPER, edgecolor=c, lw=1.05, zorder=3)
            ax.scatter(wd, y, s=23, c=c, edgecolor=PAPER, lw=.5, zorder=4)
            ax.text(wd+.026, y, f"{wd/wp:.2f}×", ha="left", va="center", fontsize=7.2, color=INK)
    ax.axhline(5.15, color=RULE, lw=.85)
    rows(ax, positions, [f"{group} · {m}" for group in ["Orion", "98%"] for m in LONG], (-.25, 10.5))
    ax.set(xlim=(0, .86), xticks=np.arange(0, .81, .2))
    compare = tiers.pivot(index=["model", "budget_mode"], columns="tier", values="cert_rate_pt")
    extra = (112*(compare.L2_joint - compare.L1_joint)).dropna().round().astype(int)
    assert (len(extra), extra.min(), extra.max()) == (24, 0, 1)
    label(fig, 585, 509, "Mean patient width", INK, 8.1)
    label(fig, RIGHT, 509, "L2 added 0–1 certificates per setting", TEAL, 7.7, True, "right")


# Figure 2, Chapter 3 --------------------------------------------------------

def paired_yield(fig, draws, summary):
    title(fig, LEFT, 556, "g", "Spatial errors reduce window certification at 98%")
    v = summary.loc[.98].loc[MODES]
    win = v.iloc[:3]
    ratio = win.C_iid_mean / win.C_spatial_mean
    pool = v.loc[POOL]
    label(fig, LEFT, 573, f"Window yields fall {ratio.min():.2f}–{ratio.max():.2f}×   " +
          r"($P\leq 8.4\times10^{-6}$)", RED, 8, True)
    label(fig, LEFT, 586, f"Total pool   {pool.C_iid_mean:.2%} → {pool.C_spatial_mean:.2%}   " +
          f"(P = {pool.delta_C_sign_p:.2f})", TEAL, 7.9, True)
    key(fig, 80, 599, "i.i.d.", BLUE, hollow=True)
    key(fig, 131, 599, "Spatial", RED, "D")
    key(fig, 184, 599, "IQR", SLATE, "")
    label(fig, 273, 599, "i.i.d. / spatial", INK, 7.5, True, "center")
    ax = axes(fig, 77, 609, 248, 731, "x")
    levels = [4.55, 3.55, 2.55, 1.20, .20]
    ax.axhspan(2.05, 5.05, color=P["CORAL_LT"], alpha=.48, lw=0)
    ax.axhspan(-.30, 1.70, color=P["TEAL_LT"], alpha=.55, lw=0)
    for i, ((mode, row), y) in enumerate(zip(v.iterrows(), levels)):
        s = draws[(draws.target_acc == .98) & (draws.budget_mode == mode)]
        xi, xs = 100*row.C_iid_mean, 100*row.C_spatial_mean
        ax.hlines(y, xs, xi, color=SLATE, lw=1.5)
        for arm, x, mk, c, dy in [("iid", xi, "o", BLUE, .21), ("spatial", xs, "D", RED, -.21)]:
            q1, q3 = np.percentile(s["C_"+arm]*100, [25, 75])
            ax.hlines(y+dy, q1, q3, color=c, alpha=.7, lw=1.45)
            ax.scatter(x, y, marker=mk, s=38 if arm == "iid" else 24,
                       facecolor=PAPER if arm == "iid" else c, edgecolor=c if arm == "iid" else PAPER,
                       lw=1.4 if arm == "iid" else .65, zorder=4)
        ax.text(1.145, y, f"{xi/xs:.2f}×", fontsize=7.8, weight="bold",
                color=RED if i < 3 else TEAL, transform=ax.get_yaxis_transform(),
                ha="center", va="center")
    rows(ax, levels, LONG, (-.35, 5.1))
    ax.set(xlim=(-.15, 20.5), xticks=[0, 5, 10, 15, 20], xlabel="Mean certified patients (%)")


def paired_changes(fig, draws, summary):
    title(fig, 301, 556, "h", "Paired changes in certification yield at 98%")
    label(fig, 301, 573, "Window yield fell in 27–29 of 30 paired draws.", INK, 7.9, True)
    label(fig, 301, 586, "Each point represents one draw. Boxes show the IQR.")
    ax = axes(fig, 335, 609, 568, 731, "y")
    ax.axhspan(-17.5, 0, color=P["CORAL_LT"], alpha=.38)
    ax.axhline(0, color=INK, lw=.85, ls="--")
    ax.axvline(2.5, color=RULE, ls=":", lw=.9)
    rng = np.random.default_rng(3902)
    for i, mode in enumerate(MODES):
        subset = draws[(draws.target_acc == .98) & (draws.budget_mode == mode)]
        delta = 100*subset.delta_C.to_numpy()
        nneg = int(summary.loc[(.98, mode), "delta_C_n_neg"])
        assert (delta < 0).sum() == nneg and delta.min() > -17.5 and delta.max() < 12
        color = RED if i < 3 else TEAL
        ax.text(i, 1.075, f"{nneg}/30 neg.", transform=ax.get_xaxis_transform(),
                fontsize=7.25, color=color, ha="center", va="center", weight="bold")
        ax.boxplot(delta, positions=[i], widths=.48, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=P["CORAL_LT"] if i < 3 else P["TEAL_LT"],
                                 edgecolor=color, lw=1),
                   whiskerprops=dict(color=SLATE, lw=.8), capprops=dict(color=SLATE, lw=.8),
                   medianprops=dict(color=INK, lw=1.25, zorder=5))
        ax.scatter(i + rng.uniform(-.19, .19, len(delta)), delta, s=12.5, c=color,
                   alpha=.62, ec=PAPER, lw=.35, zorder=4)
    ax.set_xticks(np.arange(5), SHORT)
    ax.set(xlim=(-.5, 4.5), ylim=(-17.5, 12), yticks=[-15, -10, -5, 0, 5, 10],
           ylabel=r"$\Delta C$  ·  spatial − i.i.d. (pp)")


def accuracy_sweep(fig, tiers, summary):
    title(fig, 585, 556, "i", "Total-error pooling at 95% and 98% accuracy")
    pooled = summary.xs(POOL, level="budget_mode")
    p95, p98 = pooled.loc[.95], pooled.loc[.98]
    label(fig, 585, 573, f"95%    {p95.C_iid_mean:.2%} → {p95.C_spatial_mean:.2%}   " +
          r"($P=1.05\times10^{-5}$)", RED, 8, True)
    label(fig, 585, 586, f"98%    {p98.C_iid_mean:.2%} → {p98.C_spatial_mean:.2%}   (P = {p98.delta_C_sign_p:.2f})",
          TEAL, 7.9, True)
    key(fig, 589, 599, "i.i.d.", BLUE)
    key(fig, 636, 599, "Spatial", RED, "D")
    rule(fig, 696, 709, 599, SLATE, 1, ls="--")
    label(fig, 713, 599, "Draw 0", size=7.4)
    key(fig, 763, 599, "30-draw mean", SLATE, "")
    ax = axes(fig, 617, 609, RIGHT, 731, "y")
    sweep = tiers[(tiers.tier == L1) & (tiers.budget_mode == POOL)]
    # The archived tier sweep starts at 85%. The leftmost tick is not a zero-yield observation.
    assert set(sweep.target_acc) == {.85, .90, .95, .98} and (sweep.draw_id == 0).all()
    ax.axvspan(79.6, 82.5, color=FOG, lw=0)
    ax.text(81.05, 11, "80%\nuntested", ha="center", va="center", fontsize=7.3, color=SLATE)
    for arm, col, c, mk in [("iid", "C_iid_mean", BLUE, "o"), ("spatial_corr", "C_spatial_mean", RED, "D")]:
        s = sweep[sweep.error_structure == arm].sort_values("target_acc")
        ax.plot(100*s.target_acc, 100*s.cert_rate_pt, ls="--", lw=1.2, c=c,
                marker=mk, ms=5.6 if mk == "o" else 3.6, mfc=PAPER, mec=c, mew=1)
        ax.plot(100*pooled.index, 100*pooled[col], color=c, lw=1.9, marker=mk, ms=5.1,
                mec=PAPER, mew=.5)
    ax.set(xlim=(79.6, 99.2), xticks=[80, 85, 90, 95, 98], ylim=(-.8, 20),
           yticks=[0, 5, 10, 15, 20], ylabel="Certified patients (%)", xlabel="Target accuracy (%)")


def modes_axis(ax):
    ax.axvline(2.5, color=RULE, ls=":", lw=.85)
    ax.set_xticks(range(5), SHORT)
    ax.set_xlim(-.5, 4.5)


def distribution(ax, i, values, marker, color):
    a, b = np.percentile(values, [10, 90])
    ax.vlines(i, a, b, color=color, lw=1.1, zorder=2)
    ax.hlines([a, b], i-.043, i+.043, color=color, lw=.9)
    ax.scatter(i, np.mean(values), marker=marker, s=21, c=color, ec=PAPER, lw=.5, zorder=4)


def witness_expansion(fig, draws, summary):
    title(fig, LEFT, 783, "j", "Spatial errors widen the witness interval")
    for acc, mode in [(.95, MODES[2])] + [(.98, m) for m in MODES[:3]]:
        r = summary.loc[acc, mode]
        assert r.delta_W_primal_n_pos == 30 and np.isclose(r.delta_W_primal_sign_p, 2**-29, atol=1e-14)
    label(fig, LEFT, 800, r"30/30 wider   ·   $P=1.86\times10^{-9}$", RED, 8, True)
    label(fig, LEFT, 813, "All windows at 98% and the total-error window at 95%")
    key(fig, LEFT+3, 827, "95%", GOLD, "^")
    key(fig, 72, 827, "98%", TEAL, "s")
    label(fig, 124, 827, "Mean and 10th–90th percentiles", size=7.4)
    ax = axes(fig, 50, 837, 286, 929, "y")
    modes_axis(ax)
    ax.axhline(0, c=SLATE, ls="--", lw=.75)
    for i, mode in enumerate(MODES):
        for acc, offset, mk, c in [(.95, -.11, "^", GOLD), (.98, .11, "s", TEAL)]:
            vals = draws[(draws.target_acc == acc) & (draws.budget_mode == mode)].delta_W_primal
            distribution(ax, i+offset, vals, mk, c)
    ax.set(ylim=(-.039, .212), yticks=[0, .05, .10, .15, .20],
           ylabel=r"$\Delta W_{\rm primal}$  ·  spatial − i.i.d.")


def safety(fig, paired, draws):
    title(fig, 301, 783, "k", "Set coverage and unconditional false certificates")
    all_draws = paired[paired.row_type == "draw"]
    all_means = paired[paired.row_type == "summary"][["cov_set_iid_mean", "cov_set_spatial_mean"]]
    lo, hi = all_means.to_numpy().min(), all_means.to_numpy().max()
    n = int(all_draws.n_patients.sum())
    f_i, f_s = int(all_draws.fcert_iid.sum()), int(all_draws.fcert_spatial.sum())
    assert (n, len(all_means), f_i, f_s) == (100800, 30, 174, 134)
    label(fig, 301, 800, f"30 draws × 30 settings   ·   Mean coverage {lo:.1%}–{hi:.1%}", INK, 7.9, True)
    label(fig, 301, 813, f"False / all   ·   {f_i/n:.2%} i.i.d. and {f_s/n:.2%} spatial   ·   {n:,} per arm", size=7.5)
    ax = axes(fig, 335, 837, 568, 929, "y")
    modes_axis(ax)
    ax.axhspan(90, 100, color=P["TEAL_LT"], alpha=.4, lw=0)
    ax.axhline(90, ls="--", c=SLATE, lw=.9)
    for x, a, arm, c, marker, offset, text in [
            (305, .95, "iid", GOLD, "o", -.26, "95% i.i.d."),
            (368, .95, "spatial", TEAL, "D", -.09, "95% spatial"),
            (444, .98, "iid", BLUE, "o", .09, "98% i.i.d."),
            (509, .98, "spatial", RED, "D", .26, "98% spatial")]:
        key(fig, x, 827, text, c, marker)
        for i, m in enumerate(MODES):
            vals = draws[(draws.target_acc == a) & (draws.budget_mode == m)]["cov_set_"+arm]
            distribution(ax, i+offset, 100*vals, marker, c)
    ax.set(ylim=(87.5, 100.65), yticks=[88, 90, 92, 94, 96, 98, 100],
           ylabel="Patient set coverage (%)")


def conditional_risk(fig, draws):
    title(fig, 585, 783, "l", "Yield and conditional false-certificate risk at 98%")
    # Sum counts over all 30 draws, including zero-yield draws in the yield denominator.
    sums = draws[draws.target_acc == .98].groupby("budget_mode").sum(numeric_only=True).loc[MODES]
    assert (sums.n_patients == 3360).all()
    pool = sums.loc[POOL]
    label(fig, 585, 800, f"Total pool    {pool.fcert_iid:.0f}/{pool.n_cert_iid:.0f} i.i.d.   ·   " +
          f"{pool.fcert_spatial:.0f}/{pool.n_cert_spatial:.0f} spatial", INK, 8, True)
    label(fig, 585, 813, "Each budget covers 3,360 patient evaluations per arm.")
    key(fig, 589, 827, "i.i.d.", BLUE, hollow=True)
    key(fig, 634, 827, "Spatial", RED, "D")
    label(fig, 692, 827, "Lines connect the same budget mode.", size=7.4)
    ax = axes(fig, 617, 837, RIGHT, 929, "both")
    for i, (_, s) in enumerate(sums.iterrows()):
        cert = np.array([s.n_cert_iid, s.n_cert_spatial])
        assert (cert > 0).all()
        x = 100*cert/s.n_patients
        y = 100*np.array([s.fcert_iid, s.fcert_spatial])/cert
        ax.plot(x, y, lw=1.0, c=SLATE if i < 3 else TEAL, ls="--" if i == 1 else "-")
        ax.scatter(x[0], y[0], s=29 if i != 1 else 9, marker="o", ec=BLUE, fc=PAPER, lw=1, zorder=3)
        ax.scatter(x[1], y[1], s=19 if i >= 2 else 14, marker="D", ec=PAPER, fc=RED, lw=.45, zorder=4)
        if i < 2:
            # Both spatial arms had zero false certificates, with different denominators.
            name = ("Worst", "Size-aware")[i]
            pos = [(1.85, 1.20), (6.47, -.22)][i]
            ax.annotate(f"{name}  {s.fcert_spatial:.0f}/{cert[1]:.0f}", xy=(x[1], y[1]), xytext=pos,
                        ha="center", va="center", fontsize=7.3, color=SLATE, weight="bold",
                        arrowprops=dict(arrowstyle="-", color=MIST, lw=.75, shrinkB=2.6))
    for x, y, name in [(5.25, 3.64, "Total window"),
                       (12.55, 1.36, "Patient pool"), (16.8, 3.50, "Total pool")]:
        ax.text(x, y, name, ha="center", va="center", fontsize=7.5, color=SLATE, weight="bold")
    ax.set(ylim=(-.56, 4.03), yticks=[0, 1, 2, 3, 4], xlim=(0, 20),
           xticks=[0, 5, 10, 15, 20], ylabel="False / certified (%)", xlabel="Certification yield (%)")


def build_fig2():
    radius = pd.read_csv(RESULTS / "m1_radius.csv.gz")
    vm = radius[radius.source == "vm_CD3"]
    phase_table = pd.read_csv(RESULTS / "m1_phase_transition.csv")
    audit = pd.read_csv(RESULTS / "m2_audit_summary.csv")
    real = pd.read_csv(RESULTS / "m3_conformal_summary.csv")
    pts = pd.read_csv(RESULTS / "m3_conformal_patients.csv.gz")
    tiers = pd.read_csv(RESULTS / "m3_accuracy_tiers.csv")
    tiers = tiers[tiers.study == "All_112pts"]
    paired = pd.read_csv(RESULTS / "m3_paired_delta.csv")
    joint = paired[paired.tier == L1]
    draws = joint[joint.row_type == "draw"]
    summary = joint[joint.row_type == "summary"].set_index(["target_acc", "budget_mode"])
    counts = draws.groupby(["target_acc", "budget_mode"]).draw_id.nunique()
    assert len(draws) == 300 and len(counts) == 10 and (counts == 30).all()

    fig = page()
    chapter(fig, 16, 1, "EXACT MINIMUM-FLIP RADII & SINGLE-CELL ACCURACY PHASE CLIFF",
            BLUE, "Virtual CD3   ·   686 fields   ·   43,860 cells")
    radii(fig, vm)
    fragility(fig, vm)
    phase(fig, phase_table, audit)
    chapter(fig, 272, 2, "REAL-COHORT ORACLE-FREE CONFORMAL CERTIFICATION LIMITS", TEAL,
            "Patient-split calibration   ·   nominal coverage 90%")
    coverage_map(fig, real, pts)
    measured_certificate(fig, pts)
    lp_bounds(fig, real, tiers)
    chapter(fig, 532, 3, "30 LOCKED PAIRED DRAWS: SPATIAL ERROR CORRELATION COLLAPSE VS PATIENT POOLING",
            RED, "L1 joint   ·   112 patients   ·   λ = 0.65")
    paired_yield(fig, draws, summary)
    paired_changes(fig, draws, summary)
    accuracy_sweep(fig, tiers, summary)
    rule(fig, LEFT, RIGHT, 767)
    witness_expansion(fig, draws, summary)
    safety(fig, paired, draws)
    conditional_risk(fig, draws)
    label(fig, LEFT, 962, "Paired sign tests   ·   L1 uses three scores for windows and two for pools", size=7.4)
    label(fig, 301, 962, "L1 only   ·   300 rows   ·   mean and 10th–90th percentiles", size=7.4)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in [("NM_MainFig1_partial_id", build_fig1),
                        ("NM_MainFig2_radii_conformal", build_fig2)]:
        fig = build()
        try:
            overlaps = ms.audit_text_overlaps(fig)
            print(f"{name}: audit_text_overlaps(fig) = {overlaps} ({len(overlaps)} overlaps)")
            if overlaps:
                raise ValueError(f"Text overlaps in {name}")
            for ext in ("png", "pdf"):
                fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor=PAPER,
                            bbox_inches="tight", pad_inches=0.14)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()

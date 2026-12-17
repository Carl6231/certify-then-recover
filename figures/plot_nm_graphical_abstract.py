"""Certify, then recover. Render the Round 39 graphical abstract from frozen results.

The forest separates means over all draws from the original first verification
draw and its exact interval. M7/M9 order fields by patient then field. The
signed M8 arms order them by patient, core and field before reflection.
"""
from __future__ import annotations


from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache

# Reuse the Fig. 6 palette, cohort keys and sampling example.
from plot_nm_fig5_6 import (
    ms, m6, m7, m8, m9, one, table, seed, OUT, CORE, SIDE, DEMO_ROI_IDS,
    A8, C0, ALL, ORION, CRC, GPPI, HT, OPT, INK, SLATE, MIST, LINE,
    WHITE, BLUE, TEAL, JADE, GOLD, RED,
)
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

STEM = "NM_GraphicalAbstract_certify_then_recover"
SIZE, DPI, PAD = (12.4, 5.8), 300, .16
W, H = ((v - 2*PAD)*72 for v in SIZE)
F = .20
P = ms.PAL
DESIGN = (Path(__file__).resolve().parents[1] / "docs" / "design.md").read_text(encoding="utf-8")
CRC_KEY = dict(contrast=CRC, design="cohort", graph=A8, estimand="D",
               model="projected_T", rule="youden_z")


def documented(*items):
    """Check the subset reported in the design text at its original precision."""
    for item in items:
        assert item in DESIGN, f"Check design.md against the frozen tables: {item}"


def signed(x, digits=1):
    if round(x, digits) == 0:
        return f"{0:.{digits}f}"
    return f"{x:+.{digits}f}".replace("-", "−")


def pct(x):
    return f"{x:.0%}" if x in (0, 1) else f"{x:.1%}"


@dataclass
class Recovery:
    proxy: float
    mean: float
    truth: float
    draw: np.ndarray
    original: float
    exact: float


def draw_one(y, x, a, p, bounds, starts, keep, order, truth, proxy):
    """Replay the registered first mask, without deriving endpoints from mean widths."""
    np.testing.assert_allclose([a @ y, a @ x], [truth, proxy], atol=1.e-10, rtol=0)
    lo, hi = m9.exact_eb_evalue_ci(y, a, p, bounds, keep, x, starts, order, method=OPT)
    beta = m7.roi_beta(y, x, a, p, keep[None], starts, order[None])
    estimate = m7.roi_estimate(y, a, p, keep[None], beta*x)[0][0]
    assert lo <= hi and np.isfinite([lo, hi, estimate]).all()
    return np.array([lo, estimate, hi])


def forest_rows(mc, cohort, crc):
    graphs = m7.m5.load_graphs()
    fields = table("m5_multigraph_fields")
    power = table("m7_directional_recovery")

    @lru_cache(None)
    def support(graph, i):
        return m9.tight_graph_support(graphs[graph][i], "D")

    def cohort_row(dataset, graph, model, rule):
        key = dict(dataset=dataset, graph=graph, model=model, rule=rule,
                   estimand="D", f=F, method=GPPI)
        r = one(mc, **key)
        v = one(cohort, **key, ci=OPT)
        old = one(power, **key)
        np.testing.assert_allclose([v.theta_true, v.theta_proxy], [r.theta_true, r.theta_proxy])
        assert r.n_mc == v.n_mc == crc.n_mc
        fs = graphs[graph]
        ids = sorted((i for i, g in enumerate(fs) if dataset == ALL or g.study == "Orion"),
                     key=lambda i: (fs[i].study, fs[i].patient, fs[i].field))
        pop = m7.population(dataset, [fs[i] for i in ids])
        q = fields[(fields.graph == graph) & (fields.model == model) & (fields.rule == rule)]
        q = q.set_index(["study", "field"], verify_integrity=True)
        y, x = q.loc[[(g.study, g.field) for g in pop.fields], ["D_true", "D_pred"]].to_numpy().T
        p = pop.design(F)
        tag = dataset, F, "real", 0
        keep = m7.rng("roi", *tag).random(len(ids)) < p
        order = m7.rng("order", *tag).random(len(pop.starts)).argsort()
        sample = draw_one(y, x, pop.a, p, np.array([support(graph, i) for i in ids]),
                          pop.starts, keep, order, r.theta_true, r.theta_proxy)
        # T–B rows are estimation errors. Orion is D itself, with zero as the null.
        offset = r.theta_true if dataset == ALL else 0.
        return Recovery(100*(r.theta_proxy-offset), 100*(r.theta_true+r.bias-offset),
                        100*(r.theta_true-offset), 100*(sample-offset), old.e_power,
                        v.event1_prob if dataset == ALL else v.event2_prob)

    def contrast_row():
        fs = graphs[A8]
        folds, preds = m8.m5.predict(fs)
        labels = m8.real_labels(fs, folds, preds)
        ids = sorted(range(len(fs)), key=lambda i: (fs[i].study, fs[i].patient, fs[i].core, fs[i].field))
        pop = m7.population(ALL, [fs[i] for i in ids])
        key = (crc.model, crc.rule, 0)
        cols = [0, 1 + m8.REAL.index(key)]
        ep = m7.endpoint([], pop, A8, "D", [key], [labels[i][:, cols] for i in ids])
        c, = (c for c in m8.comparisons(ep) if c.name == crc.contrast and c.design == crc.design)
        tight = np.array([support(A8, ids[i]) for i in c.ids])
        a, values, bounds = m8.reflect(c.weights, ep.values[c.ids], tight)
        p = m7.probabilities(a, pop.n[c.ids], pop.study[c.ids], F)
        tag = c.name, c.design, F
        keep = np.random.default_rng(seed(("m8roi", tag))).random(len(p)) < p
        order = np.random.default_rng(seed(("m8order", tag))).random(len(c.starts)).argsort()
        sample = draw_one(*values.T, a, p, bounds, c.starts, keep, order, crc.delta_true, crc.delta_pred)
        return Recovery(100*crc.delta_pred, 100*crc.gppi_mean, 100*crc.delta_true,
                        100*sample, crc.e_bias_detection, crc.eb_opt_bias_detection)

    return [cohort_row(ALL, graph, "vm_CD3", "half_count") for graph in (C0, A8)] + [
        contrast_row(), cohort_row(ORION, A8, "actual_T", "youden_raw")]


def lung_example():
    """Exactly the Main Fig. 6 draw on six ROIs, with four shown at the same scale."""
    lung, _ = m6.load_niche()
    lookup = {g.field: g for g in lung}
    fields = [lookup[k] for k in DEMO_ROI_IDS]
    ref = table("m6_niche_fields")
    ref = ref[ref.graph == "0-20um"].set_index("field", verify_integrity=True)
    assert all(g.core == CORE and (g.n, g.m) == tuple(ref.loc[g.field, ["n", "m"]]) for g in fields)
    n, m = sum(g.n for g in fields), sum(g.m for g in fields)
    drawn = np.zeros(n, bool)
    drawn[np.random.default_rng(3917).choice(n, round(F*n), replace=False)] = True
    masks = np.split(drawn, np.cumsum([g.n for g in fields[:-1]]))
    intact = sum((s[g.edges_u] & s[g.edges_v]).sum() for g, s in zip(fields, masks))
    target = next(i for i, g in enumerate(fields) if g.field == CORE + "_10_19")
    assert (len(fields), n, m, intact, fields[target].m) == (6, 150, 281, 8, 58)
    assert len(set(g.core for g in lung)) == ref.core.nunique()
    return fields, masks, target, intact, m, ref.core.nunique()


def page():
    ms.set_editorial_style()
    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42,
                         "pdf.compression": 9, "axes.axisbelow": True,
                         "figure.autolayout": False, "image.composite_image": False})
    fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor=WHITE)
    # The paper inside the specified tight padding is the coordinate system (pt).
    sheet = axes(fig, 0, 0, W, H)
    sheet.set(xlim=(0, W), ylim=(H, 0))
    return fig, sheet


def axes(fig, x, y, w, h):
    fw, fh = SIZE[0]*72, SIZE[1]*72
    ax = fig.add_axes([(x + PAD*72)/fw, 1-(y+h+PAD*72)/fh, w/fw, h/fh])
    ax.set(xticks=[], yticks=[])
    ax.set_axis_off()
    return ax


def text(ax, x, y, s, size=7.6, color=SLATE, bold=False, ha="left", **kwargs):
    return ax.text(x, y, s, ha=ha, va="center", color=color, fontsize=size,
                   weight="bold" if bold else "normal", **kwargs)


def rule(ax, x, x2, y, color=LINE, lw=.65):
    ax.plot([x, x2], [y]*2, lw=lw, color=color, solid_capstyle="butt")


def dot(ax, x, y, color, marker="o", size=23, hollow=False):
    ax.scatter(x, y, facecolors=WHITE if hollow else color, edgecolors=color if hollow else WHITE,
               marker=marker, linewidths=.95 if hollow else .6, s=size, zorder=5)


def frame(ax, x, y, w, h, fill=WHITE, edge=LINE, radius=0):
    if radius:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    fc=fill, ec=edge, lw=.65))
    else:
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=.65))


def header(ax, ow):
    for left, width, color, fill in [(209, 200, BLUE, "#F7F9FC"), (428, 213, TEAL, "#F3FAF9")]:
        frame(ax, left, 1, width, H-1.5, fill)
        rule(ax, left, left+width, 1, color, 1.6)
    for x in (199.5, 418.5, 650.5):
        ax.plot([x-5.6, x+5.6], [18, 18], color=MIST, lw=1.05)
        ax.plot([x+1.7, x+5.6, x+1.7], [14.5, 18, 21.5], color=MIST, lw=1.05)
    text(ax, .3, 17, "Misclassification flips spatial mixing", 10.65, INK, True)
    text(ax, 219, 17, "Stage 1 · Certify", 12.5, BLUE, True)
    text(ax, 438, 17, "Stage 2 · Recover", 12.5, TEAL, True)
    text(ax, 661, 17, "Design-unbiased recovery & scope", 11.55, INK, True)
    text(ax, .3, 33, f"Orion {ow.tissue.site}   ·   {ow.tissue.field}   ·   8–20 µm", 8.15)
    text(ax, 219, 33, r"Fixed graph $G$ + calibrated error set $\mathcal{U}(z)$", 8.15)
    text(ax, 438, 33, f"{F:.0%} whole-ROI verification · adaptive Graph-PPI", 8.15)
    text(ax, 660, 33, f"{F:.0%} whole-ROI verification · exact 95% " + r"$E_{\rm eb\_opt}$ CIs", 8.15)


def graph_tile(ax, ow, labels, changes=None):
    t = ow.tissue
    ms.draw_spatial_graph_on_tissue(ax, t.rgb, t.xy_px, t.graph.edges_u, t.graph.edges_v,
                                    labels, highlight_nodes=changes, node_size=10.8, fade_he=.76)
    # Preserve the original marker/edge proportions at this smaller print size.
    for marks in ax.collections:
        marks.set_linewidth(.76 * np.asarray(marks.get_linewidths()))
    ax.set_axis_off()


def misclassification(fig, sheet, ow, vm, audit, bio):
    t = ow.tissue
    row = one(vm, field=t.field)
    assert t.field == "6d961049b5b6" and (t.graph.n, t.graph.m) == (row.n, row.m)
    assert row.fp == ow.fp == row.fn == ow.fn == 5
    assert len(ow.flipped_pred) == len(ow.flipped_min) == len(ow.flipped_max) == row.wrong == 10
    np.testing.assert_allclose(
        [ow.D_true, ow.D_pred, ow.L_primal, ow.U_primal, ow.L_dual, ow.U_dual],
        [row.D_true, row.D_pred, row.inv_L_primal, row.inv_U_primal, row.inv_L_primal,
         row.inv_U_primal], atol=1.e-9, rtol=0)
    assert ow.D_pred < 0 < ow.D_true and ow.L_primal < 0 < ow.U_primal
    text(sheet, .3, 50, "H&E", 8.8, INK, True)
    text(sheet, 96, 50, "Measured mIF", 8.8, INK, True)
    for x, img in ((0., t.rgb), (96., ms.render_mif_composite(t.dna, t.cd3, t.cd20))):
        ax = axes(fig, x, 58, 94, 94)
        ax.imshow(img, origin="upper", interpolation="bilinear")
        ax.set(xlim=(-.5, img.shape[1]-.5), ylim=(img.shape[0]-.5, -.5))
        if not x:
            length = 20/(t.mpp*img.shape[1])
            ax.add_patch(Rectangle((.695, .027), .278, .147, fc=INK, ec="none", alpha=.78,
                                   transform=ax.transAxes))
            ax.plot([.834-length/2, .834+length/2], [.061, .061], transform=ax.transAxes,
                    color=WHITE, lw=1.65, solid_capstyle="butt")
            text(ax, .834, .122, "20 µm", 6.4, WHITE, True, "center", transform=ax.transAxes)
        else:
            ax.add_patch(Rectangle((.028, .027), .755, .118, fc=INK, ec="none", alpha=.76,
                                   transform=ax.transAxes))
            for pos, name, color in [(.065, "DNA", "#4DA6FF"), (.293, "CD3", "#22E58A"),
                                      (.52, "CD20", "#FFB830")]:
                text(ax, pos, .085, name, 6.8, color, True, transform=ax.transAxes)
    graph_tile(axes(fig, 0, 154, 94, 94), ow, ow.y_true)
    graph_tile(axes(fig, 96, 154, 94, 94), ow, ow.y_pred_vm, ow.flipped_pred)
    for mid, name, desc, val, color in [(47, "True graph", "Mixed", ow.D_true, TEAL),
                                         (143, "Virtual CD3", "False segregation", ow.D_pred, RED)]:
        text(sheet, mid, 256, name, 8.45, INK, True, "center")
        text(sheet, mid, 268.5, f"D = {signed(val, 3)}", 10.1, color, True, "center")
        text(sheet, mid, 280, desc, 7.65, color, False, "center")
    dot(sheet, 4, 294, BLUE)
    text(sheet, 10, 294, "T", 7.2)
    dot(sheet, 28, 294, GOLD, "s", 20)
    text(sheet, 34, 294, "B", 7.2)
    rule(sheet, 50, 61, 294, TEAL, 1.35)
    text(sheet, 65, 294, "T–B edge", 7.2)
    dot(sheet, 119, 294, RED, size=24, hollow=True)
    text(sheet, 126, 294, f"{row.wrong} label flips", 7.2)

    a = one(audit, study="ALL")
    assert a.inv_non_id_fields == vm.inv_non_id.sum() and a.fields == len(vm)
    forward, reverse = a.flip_mixed_to_seg_rate, a.flip_seg_to_mixed_rate
    real = bio[bio.source != "lung_simulation"]
    c = one(real, **CRC_KEY)
    count = real.sign_reversal.sum()
    assert not real.significant_opposite.any() and c.sign_reversal
    documented(f"All {len(real)} real cell-contrast rows", f"{count} reverse",
               f"{c.delta_true:+.6f}", f"{c.delta_pred:.6f}")
    for y, value, title, detail in [
        (318, f"{a.inv_non_id_fields}/{a.fields}", f"{a.inv_non_id_field_rate:.1%} admit both signs",
         "Fields with oracle FP/FN counts"),
        (348, f"{forward/reverse:.2f}×", "Mixed → segregated",
         f"{forward:.1%} vs {reverse:.1%} in reverse"),
        (378, f"{count}/{len(real)}", "Group contrasts flip sign",
         f"CRC   {signed(c.delta_true*100)} → {signed(c.delta_pred*100)} pp")]:
        rule(sheet, 0, 190, y-15)
        text(sheet, .3, y, value, 12.55, RED, True)
        text(sheet, 57, y-5.4, title, 8.15, INK, True)
        text(sheet, 57, y+5.7, detail, 7.45)


def phase_curve(fig, s, audit):
    phase = table("m1_phase_transition")
    q = phase[(phase.source == "vm_CD3") & (phase.scope == "all_cohorts")].sort_values("accuracy")
    x = 100*q.accuracy.to_numpy()
    all_rate = 100*q.cert_zero_all_rate.to_numpy()
    lower = 100*q.cert_zero_nontriv_rate.to_numpy()
    upper = 100*q.cert_zero_ub_nontriv_rate.to_numpy()
    r = one(q, accuracy=.90)
    z = 100*audit[audit.study != "ALL"].accuracy_pt
    assert (r.n_fields, r.n_nontriv_B_ge_1, r.cert_zero_nontriv_count,
            r.cert_zero_ub_nontriv_count) == (686, 641, 33, 35)
    text(s, 219, 210, "Sign-certified fields (%)", 8.8, INK, True)
    for left, color, label, mk in [(219, MIST, f"All {r.n_fields}", "s"),
                                    (277, BLUE, "≥1 error allowed", "o")]:
        rule(s, left, left+13, 223, color, 1.25)
        dot(s, left+6.5, 223, color, mk, 16)
        text(s, left+17, 223, label, 7.15)
    ax = axes(fig, 236, 236, 161.5, 74)
    ax.set_axis_on()
    ax.set_facecolor("none")
    ax.set(xlim=(65, 100), ylim=(-3, 101), yticks=(0, 50, 100), xticks=(70, 80, 90, 99))
    ax.spines[["left", "bottom"]].set_color(MIST)
    ax.grid(axis="y", color=LINE, linewidth=.6)
    ax.axvspan(z.min(), z.max(), fc=P["CORAL_LT"], lw=0, zorder=0)
    ax.axvline(90, color=MIST, ls=(0, (2, 2)), lw=.65, zorder=1)
    ax.plot(x, all_rate, "s-", lw=1.1, color=MIST, ms=3.9, mec=WHITE, mew=.55)
    ax.fill_between(x, lower, upper, color=BLUE, lw=0, alpha=.28)
    ax.plot(x, lower, "o-", lw=1.65, color=BLUE, ms=4.5, mec=WHITE, mew=.6)
    text(ax, (z.min()+z.max())/2, 85, "Virt. CD3", 6.9, RED, True, "center")
    text(ax, 65.85, 71.5, f"{z.min():.1f}–{z.max():.1f}%", 6.65, RED, True)
    ax.plot([85.5, 89.35], [32, 8], color=BLUE, lw=.72)
    text(ax, 83.1, 41, f"{100*r.cert_zero_nontriv_rate:.2f}–{100*r.cert_zero_ub_nontriv_rate:.2f}%",
         7.45, BLUE, True, "center")
    text(s, 317, 331.5, "Assumed single-cell accuracy (%)", 7.25, SLATE, False, "center")
    text(s, 309, 344, f"At {r.accuracy:.0%}   ·   {r.cert_zero_nontriv_count}–{r.cert_zero_ub_nontriv_count}"
         f" of {r.n_nontriv_B_ge_1} eligible fields", 7.8, BLUE, True, "center")


def certify(fig, s, ow, audit):
    text(s, 219, 50, "MILP witnesses", 8.8, INK, True)
    text(s, 399, 50, f"{ow.fp} FP   ·   {ow.fn} FN", 7.95, BLUE, True, "right")
    for x, labels, flips, name, val, color in [
        (219, ow.witness_min, ow.flipped_min, r"$y_{\min}$", ow.L_primal, RED),
        (310, ow.witness_max, ow.flipped_max, r"$y_{\max}$", ow.U_primal, TEAL)]:
        graph_tile(axes(fig, x, 58, 89, 89), ow, labels, flips)
        text(s, x+44.5, 157, f"{name}   {signed(val, 3)}", 9.35, color, True, "center")
    left, right = 236, 382
    zero = left - ow.L_primal*(right-left)/(ow.U_primal-ow.L_primal)
    for a, b, color in [(left, zero, RED), (right, zero, TEAL)]:
        rule(s, a, b, 173, color, 1.7)
        s.plot([a, a], [169, 177], color=color, lw=1.2)
    text(s, 219, 173, r"$D^{-}$", 8.45, RED)
    text(s, 399, 173, r"$D^{+}$", 8.45, TEAL, ha="right")
    dot(s, zero, 173, INK, size=22, hollow=True)
    text(s, zero, 163.8, "0", 7, INK, True, "center")
    radii = pd.read_csv(ms.RESULTS / "m1_radius.csv.gz")
    r = radii[radii.source == "vm_CD3"]
    assert r.r_zero.median() == r.r_zero_lb.median() and len(r) == one(audit, study="ALL").fields
    text(s, 309, 190, r"Median flip radius   $r_*(0)$" + f" = {r.r_zero.median():.0f} cells",
         8.3, INK, True, "center")
    rule(s, 219, 399, 200)
    phase_curve(fig, s, audit)
    conf = table("m3_conformal_summary")
    passive = conf[conf.model == "vm_CD3"]
    assert passive.cert_rate_pt.eq(0).all()
    q = passive.query("budget_mode == 'total_error_pooled' and tier == 'L1_joint' and rule == 'half_count'")
    n, k = q.n_patients.sum(), int(q.n_patients @ q.cert_rate_pt)
    assert n == one(audit, study="ALL").patients
    frame(s, 217, 354, 184, 32, P["CERULEAN_LT"], "none", 5)
    text(s, 224, 364, f"{k}/{n}", 11.2, BLUE, True)
    text(s, 262, 364, "Virtual CD3 signs certified", 7.75, INK, True)
    text(s, 224, 377, "Passive conformal", 7.5)
    text(s, 394, 377, "Unresolved  →", 8.15, BLUE, True, "right")


def lung_panel(fig, sheet, example):
    fields, masks, target, intact, m, _ = example
    show = (0, target, 3, 5)
    for whole, left, title in [(False, 438, "Isolated nodes"), (True, 537, r"Whole ROIs  $r=1$")]:
        mid = left + 47
        text(sheet, mid, 50, title, 8.75, INK, True, "center")
        for position, i in enumerate(show):
            g = fields[i]
            selected = (whole and i == target)
            keep = np.full(g.n, selected) if whole else masks[i]
            x, y = left+48*(position % 2), 58+48*(position // 2)
            frame(sheet, x, y, 46, 46, P["TEAL_LT"] if selected else WHITE, TEAL if selected else LINE)
            ax = axes(fig, x, y, 46, 46)
            origin = np.asarray(g.field.split("_")[-2:], int)*SIDE
            xy = g.xy - origin
            assert (xy >= 0).all() and (xy < SIDE).all()
            ax.set(xlim=(-5, SIDE+5), ylim=(-5, SIDE+5), aspect="equal")
            u, v = g.edges_u, g.edges_v
            edges = np.stack([xy[u], xy[v]], axis=1)
            pairs = keep[u].astype(int) + keep[v]
            if selected:
                kept = int((pairs == 2).sum())
                assert kept == g.m
            for k, color, width, style in [(0, LINE, .5, "-"), (1, RED, .65, (0, (1, 1.5))),
                                           (2, TEAL, 1., "-")]:
                ax.add_collection(LineCollection(edges[pairs == k], colors=color,
                                                 linewidths=width, linestyles=style))
            ax.scatter(*xy[~keep].T, s=6.5, fc=WHITE, ec=P["MIST_LT"], lw=.58, zorder=3)
            dot(ax, *xy[keep].T, BLUE, size=10)
        value = kept / fields[target].m if whole else intact/m
        label = (f"{kept}/{fields[target].m} edges · all hubs" if whole else
                 f"{intact}/{m} intact  ·  " + r"$f^2$ scaling")
        text(sheet, mid, 164, pct(value), 12.5, TEAL if whole else RED, True, "center")
        text(sheet, mid, 176.5, label, 7.5, INK, False, "center")
    ident = fields[target].field.removeprefix(CORE+"_")
    text(sheet, 534.5, 189, f"Lung {CORE}  ·  {len(show)} of {len(fields)} shown  ·  ROI {ident}",
         7.15, SLATE, ha="center")
    dot(sheet, 444, 201, BLUE, size=16)
    text(sheet, 450, 201, "Verified", 7.)
    sheet.plot([485, 495], [201]*2, lw=.9, ls=(0, (1, 1.5)), color=RED)
    text(sheet, 499, 201, "One endpoint", 7.)
    rule(sheet, 554, 564, 201, TEAL, 1.3)
    text(sheet, 568, 201, "Intact edge", 7.)


def method_glyphs(s, reduction):
    # Earlier observations → frozen coefficient, paired widths, then joint routing.
    x = 443
    rule(s, x, x+23, 276, BLUE, 1.)
    for i in range(4):
        dot(s, x+i*7.6, 276, BLUE, "s" if i == 3 else "o", 17, i == 3)
    for y, half, color in [(319, 12.5, MIST), (329, 12.5*(1-reduction/100), TEAL)]:
        a, b = x+11.5-half, x+11.5+half
        rule(s, a, b, y, color, 1.15)
        s.vlines([a, b], y-2.6, y+2.6, color=color, lw=1.)
        dot(s, x+11.5, y, color, size=16)
    for y in (366, 378):
        s.plot([x, x+10, x+22], [y, y, 372], color=JADE, lw=1.2)
        dot(s, x, y, JADE, size=18)
    dot(s, x+22, 372, JADE, "D", 26)


def recover(fig, s, lung, mc, opt):
    lung_panel(fig, s, lung)
    exact = table("m7_exact_efficiency")
    base = exact.query("dataset == @ALL and graph == @A8 and estimand == 'D' and f == @F"
                       " and model == 'vm_CD3' and rule == 'youden_z'").set_index("method")
    node, tile = base.loc[[m7.NODE, m7.TILE], "mse"] / base.at[HT, "mse"]
    documented(f"{node:.2f}×", f"{tile:.2f}×", "40 µm")
    rule(s, 438, 631, 211)
    text(s, 534.5, 222, "MSE relative to whole-ROI HT  ·  T–B, 8–20 µm", 7.95, INK, True, "center")
    for x, value, label in [(440, node, "nodes"), (530, tile, "40 µm tiles")]:
        text(s, x, 239, f"{value:.2f}×", 12.4, TEAL, True)
        text(s, x+41, 239.5, label, 7.8)

    noisy = ["vm_CD3", "projected_T"]
    adaptive = mc[mc.model.isin(noisy) & (mc.method == GPPI)]
    worst = (1/adaptive.mse_eff_vs_roi).max()
    limit = np.ceil(worst*1000)/1000
    fixed = 1/exact[exact.model.isin(noisy) & (exact.method == "coupled_GPPI_fixed_1") &
                    (exact.estimand == "D") & (exact.f == F)].mse_eff_vs_roi
    strong = mc[mc.model.isin(["actual_T", "sim_90", "sim_95"]) & (mc.method == GPPI) &
                (mc.estimand == "D") & (mc.f == F)].mse_eff_vs_roi
    reduction = opt.width_reduction_vs_m7_pct
    narrower = reduction.gt(0).sum()
    assert worst < limit and narrower == len(opt) == 117
    documented(f"{limit:.3f}×", f"{fixed.min():.2f}×", f"{fixed.max():.2f}×",
               f"{strong.min():.2f}×–{strong.max():.2f}×", f"{opt.coverage.min():.2%}",
               f"{reduction.min():.2f}%–{reduction.max():.2f}%")
    joint = table("m10_joint_summary")
    cost = table("m10_budget_savings")
    route = joint[joint.route == "A"]
    assert route[~route.oracle].stage1_stop.eq(0).all()
    group = cost[(cost.route == "A") & (cost.dataset == ALL) & (cost.scope == "pooled_oof") &
                 (cost.budget_mode == "total_error_pooled") & (cost.f == F) &
                 cost.model.isin(noisy + ["actual_T"]) & (cost.alpha1 == .01)]
    (a1, a2), = group[["alpha1", "alpha2"]].drop_duplicates().to_numpy()
    price = group.price_pct.mean()
    assert len(group) == 10 and np.isclose(a1+a2, .05)
    documented(f"({a1:g},{a2:g})", f"+{price:.2f}%")
    strips = [
        (276, BLUE, r"Predictable control    $\hat{\beta}_t \in [0,1]$",
         f"Noisy stains   <{limit:.3f}× vs {fixed.min():.2f}–{fixed.max():.2f}× (β = 1)",
         f"Strong proxies   {strong.min():.2f}–{strong.max():.2f}× lower MSE vs HT"),
        (324, TEAL, r"Exact residual e-value   $R(s)$  ·  $E_{\rm eb\_opt}$",
         f"−{reduction.median():.2f}% median 95% CI width vs M7",
         f"{narrower}/{len(opt)} narrower   ·   ≥{opt.coverage.min():.2%} coverage"),
        (372, JADE, "Joint α-split  ·  Route A",
         r"FWER ≤ $\alpha_1+\alpha_2$" + f" = {a1+a2:.2f}   ·   ≤{route.max_joint_error.max():.1%} observed",
         f"{a1:g} / {a2:g}   ·   +{price:.1f}% width in {int(group.n_units.iloc[0])} patients")]
    for mid, color, title, line1, line2 in strips:
        rule(s, 438, 631, mid-24)
        text(s, 475, mid-12.1, title, 8.4, color, True)
        text(s, 475, mid+.55, line1, 7.35, INK)
        text(s, 475, mid+12, line2, 7.25)
    method_glyphs(s, reduction.median())


def forest(s, rows, cohort, crc, more):
    tb0, tb8, contrast, orion = rows
    ctl = one(cohort, ci=OPT, dataset=ORION, graph=C0, estimand="D", f=F, method=GPPI,
              model="actual_T", rule="youden_raw")
    oof = one(cohort, ci=OPT, dataset=ALL, graph=A8, estimand="D", f=F, method=GPPI,
              model="vm_CD3", rule="youden_z")
    checks = table("m8_verification_checks")
    for r in [crc, more]:
        ht = one(checks, check=f"CRC_HT_E_eb_opt_{r.rule}_{r.f}")
        assert abs(ht.ht_eb_opt_sign_recovery-r.eb_opt_sign_recovery) < .005
        assert abs(ht.ht_eb_opt_bias_detection-r.eb_opt_bias_detection) < .005
        documented(f"{r.eb_opt_sign_recovery:.2%}",
                   "100%" if r.eb_opt_bias_detection == 1 else f"{r.eb_opt_bias_detection:.2%}")
    documented(f"{tb8.original:.2%}", f"{orion.exact:.2%}", f"{crc.n_mc:,.0f} draws")
    for x, name, color, mark in [(663, "Proxy", RED, "D"), (699, "GPPI mean", TEAL, "o"),
                                  (753, "Truth", JADE, "D")]:
        dot(s, x, 50, color, mark, 20)
        text(s, x+6.5, 50, name, 7.15)
    rule(s, 783, 800, 50, BLUE, 1.2)
    dot(s, 791.5, 50, BLUE, size=15, hollow=True)
    text(s, 804, 50, "Draw 1 · 95% CI", 7.15)

    def xpos(v):
        assert -13 <= v <= 16
        return 745 + (v+13)*124/29

    markers = (82, 128, 174, 220)
    for y in (59, 105, 151, 197):
        rule(s, 660, W, y)
    for tick in [-10, -5, 0, 5, 10, 15]:
        x = xpos(tick)
        s.vlines(x, 59, 244, color=MIST if tick == 0 else P["GRID"],
                 lw=.84 if tick == 0 else .57, ls=(0, (3, 2)) if tick == 0 else "-")
        text(s, x, 250, str(tick).replace("-", "−"), 7.1, SLATE, ha="center")
    rule(s, 745, W, 244, MIST)
    names = [("T–B 0–20 µm", "Virt. CD3 (hc)"), ("T–B 8–20 µm", "Virt. CD3 (hc)"),
             ("CRC 8–20 µm", "HistoPlexer (OOF)"), ("Orion 8–20 µm", "Meas. CD3  ·  D < 0")]
    details = [f"{pct(tb0.exact)} bias detection", f"Bias det. {pct(tb8.original)} → {pct(tb8.exact)}",
               f"{pct(contrast.exact)} bias detection", f"{pct(ctl.event2_prob)} at 0–20 µm"]
    for i, (y, r, (name, predictor), note) in enumerate(zip(markers, rows, names, details)):
        digits = 2 if i == 2 else 1
        result = f"{signed(r.proxy, digits)} → {signed(r.mean, digits)} pp"
        if i == 3:
            result = f"{pct(r.original)} → {pct(r.exact)} detected"
        text(s, 660, y-15, name, 8.1, INK, True)
        text(s, 660, y-4.8, predictor, 7.35)
        text(s, 660, y+5.4, result, 7.75, TEAL, True)
        text(s, 660, y+15.6, note, 7.15)
        # Stagger the reference vertically: means frequently coincide with truth.
        rule(s, xpos(r.proxy), xpos(r.mean), y-10, P["MIST_LT"], 1.6)
        dot(s, xpos(r.proxy), y-10, RED, "D", 22)
        dot(s, xpos(r.mean), y-10, TEAL, size=27)
        dot(s, xpos(r.truth), y, JADE, "D", 20)
        lo, est, hi = map(xpos, r.draw)
        rule(s, lo, hi, y+10, BLUE, 1.25)
        s.vlines([lo, hi], y+7, y+13, color=BLUE, lw=.9)
        dot(s, est, y+10, BLUE, size=17, hollow=True)
    text(s, 865, markers[2], f"{signed(contrast.truth, 2)}", 7.3, JADE, True, "right")
    text(s, 660, 250, "Effect or error (pp)", 7.35, INK, True)
    text(s, 660, 263, f"T–B error · CRC ΔD (front − bulk) · Orion D   |   {crc.n_mc:,.0f} draws", 7.2)
    text(s, 660, 274, f"hc = half-count   ·   T–B OOF error {signed(100*(oof.theta_proxy-oof.theta_true))} pp at 8–20 µm", 7.2)
    text(s, 660, 285, r"Detection rates   ·   Original interval (M7) → $E_{\rm eb\_opt}$", 7.2)
    text(s, 660, 297, f"CRC direction   {crc.eb_opt_sign_recovery:.2%} at {crc.f:.0%} → "
         f"{pct(more.eb_opt_sign_recovery)} at {more.f:.0%}", 7.65, INK, True)
    text(s, 660, 308, "HT ≈ GPPI   ·   Site, cohort and assay vary together.", 7.25)


def scope(s, vm, lung, cohort):
    units = table("m9_single_unit_comparison")
    opt = units[units.ci == OPT]
    singles = opt[(opt.method == GPPI) & (opt.estimand == "D") & (opt.f == F) & (opt.theta_true < 0)]
    patient = singles[singles.dataset == ALL]
    cores = singles[singles.dataset == m7.LUNG]
    assert len(patient) == 236 and len(cores) == lung[-1]
    regions = table("m8_multimodel_regions")
    models = regions[(regions.section == "spatial_validation") &
                     (regions.marker_axis == "CD3_vs_CD20")].model.unique()
    ck = regions.dropna(subset=["CK_query", "CK_reference"]).iloc[0]
    cells, patients, studies = vm.n.sum(), vm.patient.nunique(), vm.study.nunique()
    assert set(cohort[cohort.dataset == ALL].n_cells) == {cells}
    assert set(cohort[cohort.dataset == ALL].n_units) == {patients}
    documented(f"{cells:,} T/B cells", f"{patients} patients", f"{studies} multiplex-pathology cohorts",
               f"$n = {lung[-1]}$ LUAD/LUSC cores", *models, ck.CK_query, ck.CK_reference)
    rule(s, 660, W, 315)
    for x, n, caption in [(660, cells, "T/B cells"), (722, patients, f"patients · {studies} cohorts"),
                          (816, lung[-1], "lung cores")]:
        text(s, x, 326, f"{n:,}", 12.45, JADE, True)
        text(s, x, 337.5, caption, 7.1)
    text(s, 660, 349, f"{len(models)} models   " + " · ".join(models) +
         f"   +   {ck.CK_query.split()[0]}/{ck.CK_reference}", 7.05, INK)
    rule(s, 660, W, 356)
    text(s, 660, 365, "Cohort and subcohort recovery", 8.35, INK, True)
    text(s, 660, 376, f"Patient and core CIs remain conservative (≥{opt.coverage.min():.1%} coverage).", 7.15)
    text(s, 660, 387, f"Mean detection for D < 0   ·   T–B {patient.event2_prob.mean():.2%}"
         f"   ·   lung {cores.event2_prob.mean():.0%}", 7.15)


def build():
    fig, s = page()
    ow = ms.compute_orion_witnesses()
    audit = table("m2_audit_summary").query("model == 'vm_CD3'")
    vm = pd.read_csv(ms.RESULTS / "m2_field_bounds.csv.gz").query("model == 'vm_CD3'")
    lung = lung_example()
    mc = table("m7_recovery_coverage")
    cohort = table("m9_width_power_comparison")
    contrasts = table("m8_contrast_recovery")
    crc, more = [one(contrasts, f=f, **CRC_KEY) for f in (F, .30)]
    header(s, ow)
    misclassification(fig, s, ow, vm, audit, table("m8_biological_contrasts"))
    certify(fig, s, ow, audit)
    recover(fig, s, lung, mc, cohort[cohort.ci == OPT])
    rows = forest_rows(mc, cohort, crc)
    forest(s, rows, cohort, crc, more)
    scope(s, vm, lung, cohort)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = build()
    overlaps = ms.audit_text_overlaps(fig)
    print(f"audit_text_overlaps(fig) = {len(overlaps)}")
    assert not overlaps, overlaps[:10]
    for suffix in ("png", "pdf"):
        if suffix == "pdf":
            # Embed the registered pixels losslessly. Graphs, text and rules remain vectors.
            for ax in fig.axes:
                for im in ax.images:
                    im.set_interpolation("none")
        fig.savefig(OUT / f"{STEM}.{suffix}", dpi=DPI, facecolor=WHITE,
                    bbox_inches="tight", pad_inches=PAD)
    plt.close(fig)
    with Image.open(OUT / f"{STEM}.png") as im:
        print(f"PNG = {im.width} x {im.height} px at {DPI} dpi")
        assert im.size == tuple(round(v*DPI) for v in SIZE)
    print(f"PDF = {SIZE[0]} x {SIZE[1]} in | pdf.fonttype = {plt.rcParams['pdf.fonttype']}")


if __name__ == "__main__":
    main()

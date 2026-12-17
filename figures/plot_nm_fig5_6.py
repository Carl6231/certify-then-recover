"""Nature Methods Figs. 5–6. Read frozen Round 39 results and render full-size pages."""
from __future__ import annotations

import main_fig_style as ms
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from scipy.stats import gaussian_kde
from certify_then_recover import identification as ident
from certify_then_recover.stats_utils import RESULTS

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from certify_then_recover import active_audit as m6
from certify_then_recover import recover_gppi as m7
from certify_then_recover import downstream_contrasts as m8
from certify_then_recover import evalue_sharpening as m9
from certify_then_recover.stats_utils import patient_aggregate, seed

OUT = RESULTS / "nature_figures"


DEMO_ROI_IDS = [
    "47a97c4b00cf_4_4",
    "47a97c4b00cf_2_7",
    "47a97c4b00cf_10_19",
    "47a97c4b00cf_2_11",
    "47a97c4b00cf_12_15",
    "47a97c4b00cf_11_14",
]


def _compute_lung_roi_active_ranking(
    niche_020: list[ident.FieldGraph],
    roi_g: ident.FieldGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Run exact production active_audit.py sim_90_iid fold pipeline on real lung ROI."""
    scores = {g.field: m6.scores_for(g, "sim_90_iid") for g in niche_020}
    pred_map = {}
    for split in m6.patient_splits(niche_020):
        pred_map.update(m6.predict_fold(niche_020, scores, split))
    pred = pred_map[roi_g.field]
    orders = m6._orders(roi_g, pred, "sim_90_iid")
    idx10 = m6.FRACTIONS.index(0.10)
    k10 = m6._sizes(roi_g.n)[idx10]
    top_gr = orders[("graph_risk", 0)][:k10]
    top_rand = orders[("random", 0)][:k10]
    if roi_g.field == "47a97c4b00cf_10_19":
        assert list(roi_g.cid[top_gr]) == [8007, 3240, 9492], roi_g.cid[top_gr]
    return pred.z, pred.p, top_gr, top_rand, float(pred.tau), int(pred.fold)


def _polygon_clip_patch(ax: plt.Axes, geom) -> PathPatch:
    """Build a Matplotlib clip patch from a Shapely Polygon/MultiPolygon."""
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    verts_list, codes_list = [], []
    for poly in polys:
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        codes = np.full(len(ext), MplPath.LINETO, dtype=np.uint8)
        codes[0] = MplPath.MOVETO
        codes[-1] = MplPath.CLOSEPOLY
        verts_list.append(ext)
        codes_list.append(codes)
    path = MplPath(np.vstack(verts_list), np.concatenate(codes_list))
    patch = PathPatch(path, facecolor="none", edgecolor="none", transform=ax.transData)
    ax.add_patch(patch)
    return patch


def _add_kde_wash(
    ax: plt.Axes,
    xy: np.ndarray,
    bounds: tuple[float, float, float, float],
    clip_patch: PathPatch,
    *,
    fill_colors: list[str],
    line_color: str,
    alpha_fill: float = 0.24,
    zorder: float = 1.6,
) -> None:
    """Render soft luminous 2D KDE contour wash strictly clipped inside the tissue polygon."""
    if len(xy) < 20:
        return
    minx, miny, maxx, maxy = bounds
    gx = np.linspace(minx, maxx, 76)
    gy = np.linspace(miny, maxy, 76)
    xx, yy = np.meshgrid(gx, gy)
    kde = gaussian_kde(xy.T, bw_method=0.22)
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    zmax = float(np.max(zz))
    if zmax <= 0:
        return
    levels = [zmax * f for f in (0.28, 0.52, 0.76, 1.02)]
    cf = ax.contourf(xx, yy, zz, levels=levels, colors=fill_colors, alpha=alpha_fill, zorder=zorder)
    cf.set_clip_path(clip_patch)
    cs = ax.contour(xx, yy, zz, levels=levels[:-1], colors=[line_color], linewidths=0.55, alpha=0.45, zorder=zorder + 0.1)
    cs.set_clip_path(clip_patch)


P = ms.PAL
INK, SLATE, MIST, LINE, GRID, TINT = (P[k] for k in
    ("INK", "SLATE", "MIST", "HAIRLINE", "GRID", "BG_TINT"))
BLUE, TEAL, RED, GOLD, JADE = (P[k] for k in ("CERULEAN", "TEAL", "CORAL", "MARIGOLD", "JADE"))
WHITE = "#FFFFFF"
G, U, D, R = "graph_risk", "uncertainty_only", "degree_only", "random"
POLICIES = [(U, "Uncertainty", BLUE, "s"), (G, "Graph-risk", TEAL, "o"),
            (D, "Degree", GOLD, "^"), (R, "Random", MIST, "D")]
EX, CF = "exact_fpfns", "conformal_total"
ALL, ORION, LUNG = "All_112pts", "Orion_21pts", "Lung_20cores"
A8, C0, CONTACT = m8.ANNULUS, m8.CLINICAL, m7.CONTACT
HT, GPPI, OPT = "coupled_HT_no_AI", "coupled_GPPI", "E_eb_opt"
CRC = "Schurch_front_vs_Orion_bulk"
CORE = "47a97c4b00cf"
SIDE = 96.6
ARROW = r" $\rightarrow$ "


def table(name):
    return pd.read_csv(RESULTS / (name + ".csv" + (".gz" if name in {
        "m5_multigraph_fields", "m6_active_audit_patients", "m6_niche_audit_cores",
        "m6_niche_fields", "m9_single_unit_comparison"} else "")), float_precision="round_trip")


def one(df, **where):
    for k, v in where.items():
        df = df[df[k] == v]
    assert len(df) == 1, (where, len(df))
    return df.iloc[0]


# The common page grid is in physical inches, with y measured from the top.
def axes(fig, x, y, w, h, grid=None, plain=False):
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([x/fw, 1-(y+h)/fh, w/fw, h/fh])
    if grid:
        ax.set_axisbelow(True)
        ax.grid(axis=grid)
    if plain:
        ax.set(xticks=[], yticks=[])
        ax.axis("off")
    return ax


def label(fig, x, y, s, size=7.4, color=SLATE, bold=False, ha="left"):
    return fig.text(x/fig.get_figwidth(), 1-y/fig.get_figheight(), s, ha=ha, va="center",
                    fontsize=size, weight="bold" if bold else "normal", color=color, zorder=15)


def chapter(fig, y, num, title, color):
    return


def head(fig, x, y, letter, title, subtitle=""):
    label(fig, x, y, letter, 12.8, INK, True)
    label(fig, x+.245, y+.006, title, 9.2, INK, True)
    if subtitle:
        label(fig, x, y+.225, subtitle, 7.5)


def key(fig, x, y, text, color, marker="o", size=7.1, hollow=False, ls=""):
    w, h = fig.get_size_inches()
    fig.add_artist(Line2D([(x+.01)/w, (x+.15)/w], [1-y/h]*2, transform=fig.transFigure,
                          color=color, ls=ls, lw=1.35, marker=marker, markevery=[0] if ls else [1],
                          ms=4.8, mec=color, mew=.9, mfc=WHITE if hollow else color, zorder=12))
    label(fig, x+.22, y, text, size, SLATE)


def rule(fig, x0, x1, y):
    w, h = fig.get_size_inches()
    fig.add_artist(Line2D([x0/w, x1/w], [1-y/h]*2, color=LINE, transform=fig.transFigure, lw=.65))


def dot(ax, x, y, color, marker="o", size=27, hollow=False, z=5):
    ax.scatter(x, y, s=size, marker=marker, facecolors=WHITE if hollow else color,
               edgecolors=color if hollow else WHITE, lw=1 if hollow else .55, zorder=z)


def fields_frame(ax, x, y, side, edge=LINE):
    ax.set(xlim=(x, x+side), ylim=(y, y+side), xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="box")
    for sp in ax.spines.values():
        sp.set(visible=True, color=edge, linewidth=.65)


def bar_um(ax, x, y, length):
    ax.plot([x, x+length], [y, y], color=INK, lw=2.35, solid_capstyle="butt", zorder=11)
    ax.annotate(f"{length} µm", (x+length/2, y), (0, 4.5), textcoords="offset points",
                color=INK, weight="bold", fontsize=7.5, va="bottom", ha="center", zorder=11)


def tissue(fig, niche, mf):
    """Original physical coordinates for the core, its boxed field and both scales."""
    x1, x2, x3, top, side = .27, 4.11, 7.99, 1.02, 3.63
    a, b = [axes(fig, x, top, side, side) for x in [x1, x2]]
    c = axes(fig, 8.92, top, 2.51, side)
    lc = ms.load_lung_core_spatial(CORE)
    roi = next(g for g in niche if g.field == CORE+"_10_19")
    counts = [len(lc.xy_ep), len(lc.xy_t), len(lc.xy_b), len(lc.xy_other)]
    assert counts == [1070, 2052, 73, 14044] and sum(counts) == lc.inside_total
    head(fig, x1, .59, "a", "Human lung adenocarcinoma", f"LUAD core {CORE}   ·   {sum(counts):,} cells   ·   Cartesian y-up")
    head(fig, x2, .59, "b", "Boundary selection and verification  "+r"$\mathcal{U}_S$",
         f"{roi.field}   ·   sim_90_iid   ·   fold 2")
    head(fig, x3, .59, "c", "Spatial mixing in four cohorts",
         "True D at 0–20 µm   ·   field densities and unit means")

    poly = lc.polygon_um
    ms.plot_shapely_polygon(a, poly, facecolor=TINT, edgecolor=MIST, linewidth=.75, alpha=1, zorder=1)
    clip = _polygon_clip_patch(a, poly)
    for pts, name, mid, z in [(lc.xy_ep, "CORAL", "#F6C2BE", 1.4),
                               (lc.xy_t, "CERULEAN", "#B7D9F2", 1.8)]:
        _add_kde_wash(a, pts, poly.bounds, clip, fill_colors=[P[name+"_LT"], mid, P[name+"_MID"]],
                      line_color=P[name], alpha_fill=.37, zorder=z)
    for xy, color, s, alpha in [(lc.xy_other, "#BAC9D6", .70, .66), (lc.xy_ep, RED, 2.35, .88),
                                (lc.xy_t, BLUE, 1.95, .88), (lc.xy_b, GOLD, 5.8, 1.)]:
        a.scatter(*xy.T, s=s, color=color, alpha=alpha, lw=0, zorder=4, rasterized=True)
    x0, y0, x1b, y1b = poly.bounds
    span = 1.05*max(x1b-x0, y1b-y0)
    left, low = (x1b+x0-span)/2, (y0+y1b-span)/2
    fields_frame(a, left, low, span)
    origin = np.array([10, 19])*SIDE
    a.add_patch(Rectangle(origin, SIDE, SIDE, fc="none", ec=RED, lw=1.65, zorder=8))
    a.annotate("96.6 µm ROI", origin + [SIDE, SIDE*.54], (1640, 1910), color=RED,
               weight="bold", fontsize=7.5, ha="center", va="center",
               arrowprops=dict(arrowstyle="-", lw=1.1, color=RED), zorder=9)
    bar_um(a, left+.055*span, low+.05*span, 200)
    for x, name, n, color in zip([.25, 1.47, 2.31, 2.90], ["CK+ Ep", "T", "B", "Other"],
                                  counts, [RED, BLUE, GOLD, MIST]):
        key(fig, x, 4.90, f"{name}  {n:,}", color, size=7.3)
    label(fig, x1, 5.12, "Contours show CK+ epithelial and T-cell densities within the core.", 7.1)

    z, _, selected, _, tau, fold = _compute_lung_roi_active_ranking(niche, roi)
    ids = roi.cid[selected].tolist()
    acc = int((z == roi.y_true).sum())
    assert (ids, fold, round(tau, 2), acc, roi.n) == ([8007, 3240, 9492], 2, -.18, 26, 26)
    xy = roi.xy-origin
    assert np.all((xy >= 0) & (xy < SIDE))
    fields_frame(b, 0, 0, SIDE, P["CORAL_MID"])
    diff = roi.y_true[roi.edges_u] != roi.y_true[roi.edges_v]
    segs = np.stack([xy[roi.edges_u], xy[roi.edges_v]], axis=1)
    for mask, color, lw in [(~diff, "#BFCFDD", .92), (diff, TEAL, 1.62)]:
        b.add_collection(LineCollection(segs[mask], colors=color, lw=lw, alpha=.85))
    for cls, color, marker in [(0, RED, "s"), (1, BLUE, "o")]:
        dot(b, *xy[roi.y_true == cls].T, color, marker, 79)
    b.scatter(*xy[selected].T, s=172, facecolors="none", edgecolors=GOLD, linewidths=1.9, zorder=6)
    for k, (idx, pos) in enumerate(zip(selected, [(69, 8.5), (76, 76.5), (89.5, 9)]), 1):
        b.annotate(f"{k}", xy[idx], pos, color=INK, fontsize=8.2, fontweight="bold",
                   ha="center", va="center", bbox=dict(boxstyle="circle,pad=.23", fc=P["MARIGOLD_LT"],
                   ec=GOLD, lw=.8), arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.1, shrinkB=7), zorder=9)
    bar_um(b, 5.6, 84.8, 20)
    b.text(91.5, 89.5, f"τ = {tau:.2f}   ·   {acc}/{roi.n} correct".replace("-", "−"),
           ha="right", va="center", fontsize=8.3, color=INK, weight="bold")
    key(fig, 4.05, 4.90, "CK+ Ep", RED, "s")
    key(fig, 4.94, 4.90, "T", BLUE)
    key(fig, 5.38, 4.90, "Ep–T edge", TEAL, "", ls="-")
    key(fig, 6.54, 4.90, "First 10%", GOLD, hollow=True)
    label(fig, x2, 5.12, "Graph-risk order   "+"    /    ".join(f"#{i}   {v}" for i, v in enumerate(ids, 1)),
          7.4, INK, True)

    lungs = table("m6_niche_fields").query("graph == '0-20um'")
    lung = one(table("m6_niche_epit_vs_t"), section="biology", graph="0-20um", site="overall")
    assert (len(lungs), lungs.is_segregated.sum()) == (280, 251)
    c.set(xlim=(-.80, .72), ylim=(-.43, 3.79), xticks=[-.75, -.5, -.25, 0, .25, .5], yticks=[])
    c.axvspan(-.8, 0, color=P["TEAL_LT"], alpha=.38)
    c.axvline(0, ls="--", color=MIST, lw=.9)
    c.spines["left"].set_visible(False)
    c.text(1.16, 3.62, "Unit mean", transform=c.get_yaxis_transform(), fontsize=7.1,
           ha="center", weight="bold", color=SLATE)
    rng = np.random.default_rng(394)
    for y, name, lab in zip([3, 2, 1, 0], ["Lung", "Orion", "Schurch", "Haist"],
                             ["Lung Ep–T", "Orion T–B", "Schürch T–B", "Haist T–B"]):
        color = ms.COHORT_PAL[name]
        q = lungs if name == "Lung" else mf[mf.study == name]
        units = (q.groupby("core").D_true.mean() if name == "Lung"
                 else patient_aggregate(q, ["D_true"]).D_true).to_numpy()
        mu = units.mean()
        ci = 1.96*units.std(ddof=1)/np.sqrt(len(units))
        if name == "Lung":
            assert np.isclose(mu, lung.D_true)
        values = q.D_true.to_numpy()
        pad = .14*np.ptp(values)
        assert c.get_xlim()[0] < values.min()-pad and values.max()+pad < c.get_xlim()[1]
        ms.draw_raincloud_h(c, y, values, color, height=.42, rng=rng, dot_size=0,
                            mean_ci=(mu, mu-ci, mu+ci))
        c.scatter(units, y+rng.uniform(-.29, -.065, len(units)), s=16, color=color,
                  edgecolor=WHITE, lw=.35, alpha=.78, zorder=4)
        trans = c.get_yaxis_transform()
        c.text(-.05, y+.10, lab, ha="right", va="center", color=INK, fontsize=7.6, weight="bold", transform=trans)
        c.text(-.05, y-.105, f"{len(units)} "+("cores" if name=="Lung" else "patients"),
               ha="right", va="center", fontsize=7.15, color=SLATE, transform=trans)
        c.text(1.16, y, f"{mu:+.3f}".replace("-", "−"), transform=trans, ha="center", va="center",
               weight="bold", fontsize=8.7, color=color)
    label(fig, x3, 4.98, f"Lung   ·   Geary C = {lung.geary_C:.3f}   ·   {100*lung.frac_segregated:.1f}% segregated (core-equal)",
          7.6, TEAL, True)
    label(fig, x3, 5.16, f"{int(lungs.is_segregated.sum())}/{len(lungs)} fields have D < 0. Whiskers show 95% normal CIs for mean D.", 7)
    assert np.ptp([ax.get_position().y0 for ax in (a,b,c)]) < 1e-9
    assert np.ptp([ax.get_position().y1 for ax in (a,b,c)]) < 1e-9


def reveal_axis(fig, x, y, width, height, limits, ticks):
    ax = axes(fig, x, y, width, height, grid="y")
    ax.set(xlim=(-1.8, 51.8), xticks=np.arange(0, 51, 10), ylim=limits, yticks=ticks)
    ax.set_xlabel("Cells revealed (%)")
    return ax


def curve(ax, df, strategy, col, color, mk, factor=1., ls="-", ribbon=False):
    sel = df[df.strategy == strategy].sort_values("reveal_frac")
    assert len(sel) == 6
    x = sel.reveal_frac.to_numpy()*100
    if ribbon:
        field = col.removeprefix("mean_")
        ax.fill_between(x, factor*sel[field+"_lo"].to_numpy(), factor*sel[field+"_hi"].to_numpy(),
                        color=color, alpha=.14, lw=0)
    ax.plot(x, sel[col].to_numpy()*factor, lw=1.65, color=color, marker=mk, ms=4.7,
            markeredgecolor=WHITE, markeredgewidth=.55, ls=ls, zorder=4)


def compare(df, f, baseline):
    return one(df, reveal_frac=f, strategy=G+"_minus_"+baseline)


def active(fig, mf):
    m = table("m6_active_audit")
    pt = table("m6_active_audit_patients")
    measured = m[m.regime == "actual_T"]
    ex = measured[(measured.study == "Orion") & (measured.budget_mode == EX)]
    cf = measured[(measured.study == "Orion") & (measured.budget_mode == CF)]
    ha = measured[(measured.study == "Haist") & (measured.budget_mode == CF)]
    pooled = m[m.study == "Pooled"]
    tight = pooled[(pooled.budget_mode == EX) & (pooled.regime == "sim_95_iid")]
    loose = pooled[(pooled.budget_mode == CF) & (pooled.regime == "sim_95_spatial_corr")]
    dx, exx, fx, gx, y = .27, 3.30, 6.33, 9.36, 5.86
    head(fig, dx, y, "d", "Who can be certified?", r"Orion   ·   measured CD3   ·   21 patients   ·   $n_{\rm cal}=9$")
    head(fig, exx, y, "e", "Conformal interval width", r"Mean $W_{\rm dual}$   ·   measured CD3   ·   95% bootstrap CI")
    head(fig, fx, y, "f", "Ranking depends on budget", "Patients certified (%)   ·   95% simulation   ·   n = 112")
    head(fig, gx, y, "g", "Calibration mismatches", r"$W_{\rm dual}(0)-W_{\rm dual}(f)$   ·   95% spatial, conformal")
    d = reveal_axis(fig, .68, 6.70, 2.35, 1.55, (-4, 104), [0, 25, 50, 75, 100])
    d.set_ylabel("Certified (%)")
    d.axvspan(18, 22, fc=P["TEAL_LT"], zorder=0)
    for strategy, txt, color, mk in POLICIES:
        if strategy == D:
            continue
        xx, yy = {G:(.27, 6.32), U:(1.64, 6.32), R:(.27, 6.51)}[strategy]
        key(fig, xx-.07, yy, "Exact · "+txt.lower(), color, mk)
        curve(d, ex, strategy, "cert_rate", color, mk, 100, ":" if strategy==R else "-")
    curve(d, cf, G, "cert_rate", RED, "^", 100, "--")
    key(fig, 1.57, 6.51, "Conformal · graph-risk", RED, "^", 6.95)
    un, gr = (one(ex, reveal_frac=.2, strategy=s).n_certified for s in (U, G))
    co = one(cf, reveal_frac=.3, strategy=G)
    label(fig, dx, 8.72, f"20% exact    {un:.0f}/21 uncertainty   ·   {gr:.0f}/21 graph-risk", 7.3, INK, True)
    label(fig, dx, 8.90, f"Graph-risk vs random   ·   Holm P = {compare(ex,.2,R).p_holm_cert_rate:.4f}", 7.15)
    label(fig, dx, 9.08, f"30% conformal   {co.n_certified:.0f}/21 ({co.cert_rate:.1%})   ·   Holm P = {compare(cf,.3,R).p_holm_cert_rate:.1f}", 7.15, RED, True)

    # Only two measured T–B patients have a single edge, irrespective of score.
    edge_count = mf.groupby(["study", "patient"]).m.sum()
    single = edge_count[edge_count == 1].index
    v = pt[(pt.regime=="vm_CD3") & (pt.budget_mode==CF) & (pt.strategy==G)]
    multi = v[~v.set_index(["study","patient"]).index.isin(single)]
    v30, v50 = [multi[multi.reveal_frac==f] for f in (.3,.5)]
    total = int(v[v.reveal_frac==.3].certified.sum())
    assert (len(single), len(v30), v30.certified.sum(), total, v50.certified.sum()) == (2,110,0,2,1)
    label(fig, dx, 9.325, f"Virtual CD3, conformal   ·   30% reveal   {total}/112, both single-edge   ·   multi-edge   0/110 at 30%, 1/110 at 50%", 7.55, BLUE, True)

    e = reveal_axis(fig, 3.69, 6.70, 2.37, 1.55, (.25, 1.08), [.3, .5, .7, .9, 1.0])
    e.axvline(30, color=LINE, lw=1)
    for yy, src, lab, base, name, color, marker in [
        (6.32, cf, "Orion", R, "random", TEAL, "o"),
        (6.51, ha, "Haist", U, "uncertainty", BLUE, "s")]:
        curve(e, src, base, "mean_W_dual", color, "", ls="--")
        curve(e, src, G, "mean_W_dual", color, marker, ribbon=True)
        key(fig, exx, yy, lab+" · graph-risk", color, marker, ls="-")
        key(fig, 4.82, yy, name, color, "", ls="--")
    label(fig, exx, 8.72, "30% reveal   ·   paired ΔW vs dashed line", 7.35, INK, True)
    for yy, src, lab, base, color in [(8.90, cf, "Orion", R, TEAL), (9.08, ha, "Haist", U, BLUE)]:
        row = compare(src,.3,base)
        p = f"= {row.p_holm_W_dual*1e5:.1f} × "+r"$10^{-5}$" if base==R else "< 0.0001"
        label(fig, exx, yy, f"{lab}   n = {row.n_pairs_W_dual:.0f}   {row.delta_W_dual:.3f}   ·   Holm P {p}".replace("-", "−"),
              7.3, color, True)

    for top, data, f, title, limit in [(6.36, tight, .2, "Exact FP/FN   ·   20% reveal   ·   iid", 100),
                                      (7.79, loose, .5, "Conformal   ·   50% reveal   ·   spatial", 10)]:
        label(fig, fx, top, title, 7.75, INK, True)
        ax = axes(fig, fx+.67, top+.14, 1.95, .86, plain=True)
        ax.set(xlim=(0,limit*1.24), ylim=(-.5,3.5))
        for j, (s, name, color, marker) in enumerate(POLICIES):
            row = one(data, strategy=s, reveal_frac=f)
            value = row.cert_rate*100
            ax.barh(3-j, limit, height=.44, color=GRID)
            ax.barh(3-j, value, height=.44, color=color)
            ax.text(-.055, 3-j, name, fontsize=7.15, ha="right", va="center",
                    transform=ax.get_yaxis_transform(), color=SLATE)
            ax.text(limit*1.235, 3-j, f"{value:.1f}%", ha="right", va="center",
                    fontsize=7.55, weight="bold", color=INK)
        label(fig, fx, top+1.16, f"Graph-risk vs uncertainty   ·   Holm P = {compare(data,f,U).p_holm_cert_rate:.4f}".rstrip("0"),
              7.25, SLATE)
    rule(fig, fx, 9.03, 7.645)
    label(fig, fx, 9.325, "Random values average five seeds.", 7.2)
    g = reveal_axis(fig, gx+.31, 6.36, 2.39, 1.21, (-.015, .39), [0,.1,.2,.3])
    for s, name, color, marker in POLICIES:
        curve(g, loose, s, "mean_contraction_dual", color, marker, ls=":" if s==R else "-")
    label(fig, gx, 8.055, "50% reveal   ·   patients over budget (halt)", 7.8, INK, True)
    ax = axes(fig, gx, 8.18, 2.74, .65, plain=True)
    ax.set(xlim=(-.55,3.55), ylim=(-2.55,9.4))
    for i, (s,name,color,marker) in enumerate(POLICIES):
        n = one(loose, strategy=s, reveal_frac=.5).n_infeasible_mismatch
        ax.vlines(i, 0, n, lw=2.1, color=color)
        dot(ax, i, n, color, marker, 23)
        ax.text(i+.14, n, f"{n:g}", fontsize=7.35, va="center", color=INK, weight="bold")
        ax.text(i,-1.65,name,fontsize=7.0,color=SLATE,va="center",ha="center")
    q = pt[(pt.regime=="sim_95_spatial_corr") & (pt.budget_mode==CF) & (pt.reveal_frac==.5)]
    qr = q[q.strategy==G]
    stopped = qr.status.eq("infeasible_budget_mismatch")
    assert q.false_cert.sum()==0 and not qr.loc[stopped, "covered"].any() and len(qr)==112
    label(fig, gx, 9.00, f"Graph-risk halted {stopped.sum()}/{(~qr.covered.astype(bool)).sum()} uncovered cases", 7.4, TEAL, True)
    label(fig, gx, 9.18, f"and 0/{int(qr.covered.sum())} covered cases.", 7.3)
    label(fig, gx, 9.36, "No false certificates across the four strategies.", 7.2)


def lung_gap(fig):
    n = table("m6_niche_epit_vs_t")
    cohorts = table("m6_niche_audit_cores")
    pt1 = table("m1_phase_transition")
    lung = n[(n.section=="phase_transition") & (n.graph=="8-20um") &
             (n.target=="r_zero") & n.field_cert_lb.notna()].sort_values("accuracy")
    tb = pt1[(pt1.source=="y_true") & (pt1.scope=="all_cohorts") & (pt1.accuracy<=.97)].sort_values("accuracy")
    hx, ix, jx, y = .27, 3.87, 7.61, 10.055
    head(fig, hx, y, "h", "True-label sign radius", "8–20 µm   ·   fields with a nonzero error budget")
    head(fig, ix, y, "i", "Exact vs conformal budgets", "0–20 µm   ·   90% iid sim.   ·   20 LUAD/LUSC cores")
    head(fig, jx, y, "j", "Which cores cross the certification threshold?",
         "0–20 µm   ·   90% iid   ·   graph-risk   ·   cores ranked by exact upper bound")
    h = axes(fig, hx+.47, 10.76, 2.83, 1.76, grid="y")
    h.set(xlim=(69,98.5), xticks=[70,75,80,85,90,95], ylim=(-2,68), yticks=[0,15,30,45,60],
          xlabel="Assumed cell accuracy (%)", ylabel="Fields certified (%)")
    for i, (src, col, lab, color, mk) in enumerate([(lung,"field_cert_lb","Lung Ep–T",TEAL,"o"),
                                                 (tb,"cert_zero_nontriv_rate","T–B",BLUE,"s")]):
        key(fig, hx+.35+i*1.5, 10.515, lab, color, mk, ls="-")
        h.plot(src.accuracy*100,src[col]*100,marker=mk,color=color,ms=5,mec=WHITE,mew=.6,lw=1.9)
        for accuracy in (.85,.9):
            v = one(src, accuracy=accuracy)[col]*100
            h.annotate(f"{v:.1f}%", (accuracy*100,v), (-8,11) if i==0 else (13,5) if accuracy==.85 else (3,7),
                       textcoords="offset points", fontsize=7.6, ha="center", weight="bold", color=color)
    h.fill_between(lung.accuracy.to_numpy()*100, lung.field_cert_lb_lo.to_numpy()*100,
                   lung.field_cert_lb_hi.to_numpy()*100, color=TEAL, alpha=.12, lw=0)
    label(fig, hx, 13.07, "At 90% accuracy, 39/280 lung fields have zero budget.", 7.25, INK, True)
    label(fig, hx, 13.28, "The band shows the 95% lung bootstrap interval.", 7.2)

    audit = n[n.regime=="sim_90_iid"]
    ex, cf = [audit[audit.budget_mode==b] for b in (EX,CF)]
    ax = reveal_axis(fig, ix+.45, 10.76, 2.96, 1.76, (-.9,20.9), [0,5,10,15,20])
    ax.set_ylabel("Cores certified (of 20)")
    ax.axvspan(8.5,11.5, color=P["TEAL_LT"], zorder=0)
    for off, data, strategy, name, color, mk, ls in [
        (0.,ex,G,"Exact",TEAL,"o","-"), (.77,ex,U,"Uncertainty",BLUE,"s","--"),
        (1.82,ex,R,"Random",MIST,"D",":"), (2.66,cf,G,"Conformal",RED,"^","-")]:
        curve(ax,data,strategy,"n_certified",color,mk,ls=ls)
        key(fig, ix+off-.075, 10.515, name, color, mk, 6.95)
    count = lambda src, f, s: one(src, reveal_frac=f, strategy=s).n_certified
    assert [count(src, f, G) for src in [ex,cf] for f in (0,.1)] == [8,17,0,0]
    ax.text(48,2,"conformal_total    0/20",ha="right",fontsize=7.5,weight="bold",color=RED)
    label(fig, ix, 13.025, "10% graph-risk    8/20"+ARROW+"17/20 exact   ·   0/20"+ARROW+"0/20 conformal", 7.35, TEAL, True)
    label(fig, ix, 13.215, f"vs random mean {count(ex,.1,R):.1f}/20   ·   Holm P = {compare(ex,.1,R).p_holm_cert_rate:.4f}", 7.25)
    label(fig, ix, 13.395, f"vs uncertainty {count(ex,.1,U):.0f}/20   ·   Holm P = {compare(ex,.1,U).p_holm_cert_rate:.1f}", 7.25)

    log = cohorts[(cohorts.regime=="sim_90_iid") & (cohorts.strategy==G)]
    post = log[(log.reveal_frac==.1) & (log.budget_mode==EX)].sort_values("U_dual")
    assert post.site.value_counts().to_dict()=={"LUAD":10, "LUSC":10}
    j = axes(fig, jx+.45, 10.76, 4.06, 1.76, grid="y")
    j.set(ylim=(-.205,.53), yticks=[-.2,0,.2,.4], xlim=(-.65,19.65),
          ylabel=r"Upper bound on $D$", xticks=np.arange(20))
    j.set_xticklabels([s[:4] for s in post.patient], rotation=90, fontsize=6.5)
    j.axhspan(-.205,0,color=P["TEAL_LT"], alpha=.6)
    j.axhline(0,color=INK,lw=.85)
    for i,(mode,color,name) in enumerate([(EX,TEAL,"Exact"), (CF,RED,"Conformal")]):
        key(fig, jx-.06+i*.79, 10.515, name, color)
        q = log[log.budget_mode==mode].pivot(index="patient",columns="reveal_frac",values="U_dual").loc[post.patient]
        before, after = q[0].to_numpy(), q[.1].to_numpy()
        assert (after<=before+1.e-9).all() and (after<0).sum()==(17 if mode==EX else 0)
        xs = np.arange(20)
        j.vlines(xs,after,before,colors=color,lw=1.3)
        dot(j,xs,before,color,"o",11,True)
        if mode==EX:
            j.bar(xs,after,width=.64,color=TEAL,alpha=.32)
        for site,mk in [("LUAD","o"),("LUSC","s")]:
            mask = post.site.eq(site).to_numpy()
            dot(j,xs[mask],after[mask],color,mk,22)
    key(fig, 9.48, 10.515, "0%", MIST, hollow=True)
    key(fig, 10.12, 10.515, "10% LUAD", SLATE)
    key(fig, 11.14, 10.515, "10% LUSC", SLATE, "s")
    label(fig, jx, 13.08, "At 10% reveal, all 20 conformal intervals still include zero.", 7.8, RED, True)
    label(fig, jx, 13.29, "Stage 2 estimates cohort mixing by probability sampling. IDs show core prefixes.", 7.1)


def style():
    ms.set_editorial_style()
    # The Mac Helvetica collection resolves normal and bold to the same face.
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]


def build5(niche):
    fig = plt.figure(figsize=(12.4,13.6), dpi=300, facecolor=WHITE)
    chapter(fig,.195,1,"REAL HUMAN LUNG LUAD TMA ARCHITECTURE & ACTIVE BOUNDARY SELECTION",BLUE)
    chapter(fig,5.49,2,"RETROSPECTIVE ACTIVE CELL VERIFICATION ON T–B COHORTS",TEAL)
    chapter(fig,9.67,3,"CONTROLLED-ERROR LUNG SIMULATION   ·   THE CERTIFICATION GAP BEFORE STAGE 2",RED)
    mf = table("m5_multigraph_fields").query("model=='vm_CD3' and rule=='youden_z'")
    tissue(fig, niche, mf[mf.graph==C0])
    active(fig, mf[mf.graph==A8])
    lung_gap(fig)
    return fig


def sampling(fig, niche):
    """Six real fields, centered on their M6 grid origins, with a common micron scale."""
    graph = {g.field:g for g in niche}
    fields = [graph[k] for k in DEMO_ROI_IDS]
    n = sum(g.n for g in fields)
    assert (n, sum(g.m for g in fields)) == (150,281)
    sample = np.zeros(n, bool)
    sample[np.random.default_rng(3917).choice(n, 30, replace=False)] = True
    masks = np.split(sample, np.cumsum([g.n for g in fields[:-1]]))
    rng = np.random.default_rng(3923)
    xcol = [.25, 3.27, 6.29]
    pitch, pad, w = 107., 3., 2.85
    span = SIDE + 2*pad
    for panel, (left, name, sub) in enumerate(zip(xcol,
            ["Isolated nodes", "40 µm microtiles", "Whole ROIs   "+r"$r=1$"],
            ["Simple random sample   ·   30/150 cells", "Independent tile draws   ·   20% inclusion",
             "One sampled field   ·   26/150 cells"])):
        head(fig, left, .59, "abc"[panel], name, sub)
        ax = axes(fig, left, 1.035, w, w*(pitch+span)/(2*pitch+span), plain=True)
        ax.set(xlim=(0,2*pitch+span),ylim=(0,pitch+span),aspect="equal")
        intact = broken = within = cross = verified = 0
        for k,g in enumerate(fields):
            shift = np.array([k%3,1-k//3])*pitch
            anchor = np.asarray(g.field.split("_")[-2:], dtype=int)*SIDE
            xy = g.xy-anchor+shift+pad
            pick = k==2 and panel==2
            ax.add_patch(Rectangle(shift,span,span,fc=P["TEAL_LT"] if pick else TINT,
                                   ec=TEAL if pick else LINE,lw=1.2 if pick else .65))
            if panel==0:
                sel = masks[k]
            elif panel==1:
                # Production microtiles start at the lower observed coordinate.
                low = g.xy.min(axis=0)
                bins, tid = np.unique(np.floor((g.xy-low)/40).astype(int),axis=0,return_inverse=True)
                tid = tid.ravel()
                keep = rng.random(len(bins)) < .2
                sel = keep[tid]
                for tile, on in zip(bins,keep):
                    xy0 = low-anchor+40*tile
                    dx, dy = np.minimum(40, SIDE-xy0)
                    ax.add_patch(Rectangle(shift+pad+xy0,dx,dy,fc=P["MARIGOLD_LT"] if on else "none",
                                           ec=GOLD if on else P["MIST_LT"],lw=.75 if on else .4,
                                           ls="-" if on else "--"))
            else:
                sel = np.full(g.n, pick)
            verified += sel.sum()
            u,v = g.edges_u,g.edges_v
            valid, lost = sel[u] & sel[v], sel[u] ^ sel[v]
            intact += valid.sum()
            broken += lost.sum()
            if panel==1:
                within += (valid & (tid[u]==tid[v])).sum()
                cross += (valid & (tid[u]!=tid[v])).sum()
            segments = np.stack([xy[u],xy[v]],axis=1)
            for mask,col,lw,ls in [(~(valid|lost),"#D4DEE8",.55,"-"),(lost,RED,.85,":"),
                                   (valid,TEAL,1.42,"-")]:
                ax.add_collection(LineCollection(segments[mask],colors=col,linewidths=lw,linestyles=ls,zorder=2))
            ax.scatter(*xy[~sel].T, s=9.5, facecolor=WHITE, edgecolor="#AABBCD", lw=.52,zorder=3)
            dot(ax,*xy[sel].T,BLUE,size=20)
        if panel==0:
            assert (intact,verified)==(8,30)
            text = f"{intact}/281 intact edges   ·   {intact/281:.1%}"
        elif panel==1:
            assert (intact,within,cross,broken)==(37,34,3,30)
            text = f"{intact} intact ({within} within, {cross} cross)   ·   {broken} broken"
        else:
            assert (intact,broken,verified)==(58,0,26)
            text = f"{intact}/{fields[2].m} intact in the sampled ROI"
        label(fig, left+w/2, 3.095, text, 8.05, [RED,INK,TEAL][panel], True,"center")
    key(fig,.21,3.365,"Verified cell",BLUE)
    key(fig,1.25,3.365,"Intact edge",TEAL,"",ls="-")
    key(fig,2.37,3.365,"One endpoint verified",RED,"",ls=":")
    key(fig,3.83,3.365,"Sampled tile",GOLD,"s")
    label(fig,5.13,3.365,"Six lung ROIs   ·   96.6 µm each   |   y-up",7.35)
    bar = axes(fig,7.79,3.245,w*40/(2*pitch+span),.19,plain=True)
    bar.set(xlim=(0,40),ylim=(0,1))
    bar.plot([0,40],[.37,.37],lw=2.5,color=INK,solid_capstyle="butt")
    label(fig,8.28,3.365,"40 µm",7.55,INK,True)


def martingale(fig):
    x = 9.36
    head(fig,x,.59,"d","From a sampled field to a joint decision")
    ax = axes(fig,x,.815,3.58,2.70,plain=True)
    ax.set(xlim=(0,3.58),ylim=(2.70,0))
    for top,bottom,title,c,fill in [
        (0,.51,"Predictable control",BLUE,"CERULEAN_LT"),
        (.57,1.15,"Unbiased Graph-PPI",TEAL,"TEAL_LT"),
        (1.21,2.08,"Exact observed-residual penalty",RED,"CORAL_LT"),
        (2.14,2.68,"Route A   ·   joint error control",JADE,"JADE_LT")]:
        ax.add_patch(FancyBboxPatch((0,top),3.58,bottom-top,boxstyle="round,pad=0,rounding_size=.048",
                                    fc=P[fill],ec="none",zorder=0))
        ax.text(.58,top+.13,title,weight="bold",fontsize=7.85,color=c,va="center")
    # The four glyphs use the same physical coordinate system as their labels.
    ax.plot([.09,.45],[.25,.25],lw=.85,color=BLUE)
    dot(ax,[.09,.21,.33],[.25]*3,BLUE,size=16)
    dot(ax,.45,.25,BLUE,"s",23,True)
    ax.text(.58,.365,r"$s<t\ \longrightarrow\ \widehat{\beta}_t\in[0,1]$    ·    $b_w=\widehat{\beta}_t X_w$",
            va="center",fontsize=8.0)
    for start in [.095,.31]:
        ax.add_patch(Rectangle((start,.765),.15,.18,fc=WHITE,ec=TEAL,lw=.85))
    ax.plot([.15,.39,.40,.15,.19],[.81,.84,.91,.81,.88],lw=.9,color=TEAL,marker="o",ms=2.6)
    ax.text(.58,.96,r"$\widehat{\theta}=\sum_w a_w\left[b_w+\frac{I_w}{p_w}(Y_w-b_w)\right]$",
            va="center",fontsize=9.15)
    ax.plot([.075,.47],[1.565]*2,ls="--",lw=.78,color=RED)
    ax.plot([.08,.16,.22,.32,.385,.465],[1.82,1.78,1.8,1.68,1.7,1.48],lw=1.28,color=RED)
    dot(ax,.465,1.48,RED,size=15)
    ax.text(.58,1.575,r"$R(s)=qs-\log\!\left[(1-qe^{-ps})/p\right]$",fontsize=8.45,va="center")
    ax.text(.58,1.785,r"$qe^{-ps}+pe^{qs-R(s)}\equiv 1$    ·    $q=1-p$    ·    $s>\log(q)/p$",fontsize=7.25,va="center")
    ax.text(.58,1.982,r"$s=\lambda a(Y-b′)/p$    ·    reject above $2/\alpha_2$ per tail",fontsize=7.1,va="center")
    for y in [2.32,2.52]:
        ax.plot([.10,.22,.34],[y,y,2.42],lw=1.2,color=JADE)
    dot(ax,[.10,.10],[2.32,2.52],JADE,size=14)
    dot(ax,.37,2.42,JADE,"D",32)
    ax.text(.58,2.52,r"$\alpha_1/N$ per unit   ·   $\alpha_1+\alpha_2=0.05$",fontsize=8.15,va="center")


def coupling(fig, exact, mc):
    head(fig,.25,4.11,"e","Cost of breaking edges", "MSE for D   ·   112 patients   ·   8–20 µm")
    ax = axes(fig,.67,4.91,2.23,1.46,grid="y")
    q = mc[(mc.dataset==ALL)&(mc.graph==A8)&(mc.estimand=="D")]
    for method, model, rule_name, name, color, mk, x, y in [
        ("isolated_node_HT","vm_CD3","youden_z","Node HT",SLATE,"s",.24,4.56),
        ("micro_patch_HT","vm_CD3","youden_z","Tile HT",GOLD,"^",1.23,4.56),
        (HT,"vm_CD3","youden_z","ROI HT",BLUE,"o",2.07,4.56),
        (GPPI,"actual_T","youden_raw","ROI GPPI · measured CD3",TEAL,"D",.24,4.735)]:
        g = q[(q.model==model)&(q.rule==rule_name)&(q.method==method)].sort_values("f")
        key(fig,x-.06,y,name,color,mk,6.95)
        ax.plot(g.f*100,g.mse,marker=mk,ms=4.8,mec=WHITE,mew=.55,color=color,lw=1.8)
    ax.set(yscale="log",xticks=[10,20,30], xlim=(8.8,31.2),ylim=(4.e-6,1.2e-3),
           yticks=[1.e-5,1.e-4,1.e-3],xlabel="Expected cell budget (%)")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvspan(19,21,fc=P["TEAL_LT"],zorder=0)
    ax.text(.04,.055,"log MSE",transform=ax.transAxes,fontsize=7,color=SLATE)
    label(fig,.25,6.85,"20%   ·   MSE ratio to whole-ROI HT",7.8,INK,True)
    for xx,lab in [(.25,"HT design"),(1.14,"8–20 µm"),(2.08,"0–20 µm")]:
        label(fig,xx,7.035,lab,7.1,SLATE,True)
    for i,(method,name) in enumerate([("isolated_node_HT","Node"),("micro_patch_HT","40 µm tile")]):
        y = 7.215+.17*i
        label(fig,.25,y,name,7.05)
        for j,graph in enumerate((A8,C0)):
            vals = []
            for t in [exact,mc]:
                sub = t[(t.dataset==ALL)&(t.model=="vm_CD3")&(t.rule=="youden_z")&
                        (t.f==.2)&(t.estimand=="D")&(t.graph==graph)].set_index("method")
                vals.append(sub.at[method,"mse"]/sub.at[HT,"mse"])
            label(fig,1.14+.94*j,y,f"{vals[0]:.2f} / {vals[1]:.2f}×",7.15,BLUE,True)
    label(fig,.25,7.555,"Analytic / Monte Carlo gains",7.05)


def setting(t, dataset, graph, estimand, model, rule_name, method=GPPI):
    return t[(t.dataset==dataset)&(t.graph==graph)&(t.estimand==estimand)&
             (t.model==model)&(t.rule==rule_name)&(t.method==method)&(t.f==.2)].set_index("ci")


def sharpening(fig, cohort):
    x=3.12
    head(fig,x,4.11,"f","Sharper 95% e-value intervals", "Mean width at 20%   ·   adaptive GPPI")
    opt = cohort[cohort.ci==OPT]
    assert len(opt)==117 and opt.width_reduction_vs_m7_pct.gt(0).all() and not opt.coverage.lt(.95).any()
    label(fig,x,4.67,f"−{opt.width_reduction_vs_m7_pct.median():.2f}%",15,TEAL,True)
    label(fig,x+1.02,4.63,"median width change",7.7,INK,True)
    label(fig,x+1.02,4.795,"117/117 settings narrower than M7",7.0)
    methods = [
        ("E_m7","M7",MIST,"o",0,5.04), ("E_m7_tight","Tight support",GOLD,"^",.73,5.04),
        ("Wald","Wald",SLATE,"x",2.18,5.04),
        ("E_eb_ht",r"$E_{\rm eb\_ht}$",BLUE,"s",0,5.235),
        (OPT,r"$E_{\rm eb\_opt}$",TEAL,"D",1.05,5.235)]
    for ci,name,color,mk,off,y in methods:
        key(fig,x+off-.065,y,name,color,mk,7.05)
    rows = [("All D 8–20",ALL,A8,"D"),("Orion D 8–20",ORION,A8,"D"),
            ("Orion D 0–20",ORION,C0,"D"),("Orion mSIGHT",ORION,C0,CONTACT),
            ("Lung 95% iid",LUNG,C0,"D")]
    ax = axes(fig,x+.82,5.415,2.24,1.515,grid="x")
    ax.set(xlim=(-.008,.46),ylim=(-.55,4.6),xticks=[0,.1,.2,.3,.4],yticks=[])
    ax.spines["left"].set_visible(False)
    for k,(name,data,graph,est) in enumerate(rows):
        model,rule_name = ("sim_95","iid") if data==LUNG else ("actual_T","youden_raw")
        v = setting(cohort,data,graph,est,model,rule_name).width
        yy = 4-k
        ax.text(-.03,yy+.08,name,transform=ax.get_yaxis_transform(),ha="right",va="center",
                fontsize=7.05,color=INK)
        ax.text(-.03,yy-.31,f"{v.E_m7:.3f} / {v[OPT]:.3f}",transform=ax.get_yaxis_transform(),
                color=TEAL,fontsize=6.75,ha="right",va="center",weight="bold")
        ax.plot([v.Wald,v.E_m7],[yy,yy],color=LINE,lw=2.7)
        for ci,_,color,mk,*_ in methods:
            ax.plot(v[ci],yy,marker=mk,color=color,ms=5.25 if ci==OPT else 4.5,
                    mec=SLATE if ci=="Wald" else WHITE,mew=.9 if ci=="Wald" else .4)
    label(fig,x,7.225,"M7 / exact EB   ·   measured CD3 or lung simulation",7)
    label(fig,x,7.405,f"Minimum coverage {opt.coverage.min():.2%}   ·   0/117 below 95%",7.35,TEAL,True)
    label(fig,x,7.575,f"{int(opt.empty_count.sum())} empty sets across {(opt.empty_count>0).sum()} rows, counting reused HT draws.",6.9)


def paired_width(fig, cohort, exact, mc):
    x = 6.49
    head(fig,x,4.11,"g","Does GPPI improve on HT?", "Exact EB width change vs paired HT   ·   10–30%")
    frame = cohort[(cohort.ci==OPT)&(cohort.method==GPPI)]
    groups = [("Measured CD3",["actual_T"],BLUE,18),("Lung simulation",["sim_90","sim_95"],TEAL,12),
              ("Virtual CD3",["vm_CD3"],RED,7),("Projected T",["projected_T"],GOLD,0)]
    ax = axes(fig,x+.10,4.645,2.84,1.79)
    ax.set_xscale("symlog",linthresh=1.0,base=10)
    ax.set(xlim=(-46,1.15),ylim=(-.45,3.83),yticks=[])
    ax.set_xticks([-40,-10,-2,-1,0,1],["−40","−10","−2","−1","0","+1"])
    ax.spines["left"].set_visible(False)
    ax.axvline(0,ls="--",lw=.85,color=MIST)
    for i,(name,models,color,count) in enumerate(groups):
        v = np.sort(100*(frame[frame.model.isin(models)].gppi_over_ht_width.to_numpy()-1))
        assert sum(v<0)==count
        ypos = 3-i
        ax.hlines(ypos,-45,1.1,color=GRID,lw=1.05)
        ax.hlines(ypos,v.min(),v.max(),color=color,lw=1.45)
        dot(ax,v,ypos+.092*((np.arange(len(v))%3)-1),color,size=17)
        ax.text(.0,ypos+.49,f"{name}   {count}/{len(v)}",fontsize=7.3,weight="bold",color=INK,
                transform=ax.get_yaxis_transform(),va="center")
        txt = f"{v[0]:+.2f} to {v[-1]:+.2f}%".replace("-","−")
        ax.text(.99,ypos+.49,txt,fontsize=7.05,color=color,weight="bold",ha="right",va="center",
                transform=ax.get_yaxis_transform(),bbox=dict(fc=WHITE,ec="none",pad=.35))
    label(fig,x,6.74,"Narrower settings / total   ·   symmetric log axis (%)",7)
    rule(fig,x,x+2.99,6.89)
    noisy = ["projected_T","vm_CD3"]
    adaptive = mc[mc.model.isin(noisy)&(mc.method==GPPI)]
    worst = (1/adaptive.mse_eff_vs_roi).max()
    fixed = exact[(exact.model.isin(noisy))&(exact.method=="coupled_GPPI_fixed_1")&
                  (exact.estimand=="D")&(exact.f==.2)]
    mult = 1/fixed.mse_eff_vs_roi
    assert worst<1.035
    informative = mc[(mc.model.isin(["actual_T","sim_90","sim_95"])) & (mc.method==GPPI) &
                     (mc.f==.2) & (mc.estimand=="D")].mse_eff_vs_roi
    label(fig,x,7.045,"MSE vs ROI HT   ·   noisy virtual scores",7.6,INK,True)
    label(fig,x,7.225,f"Adaptive <1.035×   ·   fixed β = 1   {mult.min():.2f}–{mult.max():.2f}×",7.35,RED,True)
    label(fig,x,7.405,"Fixed control at 20% for D. Measured CD3 and lung",7)
    label(fig,x,7.575,f"reduce MSE by factors of {informative.min():.2f}–{informative.max():.2f} at 20% for D.",7)


def detection(fig, cohort):
    x=9.76
    head(fig,x,4.11,"h","What drives detection at 20%?", "95% intervals   ·   10,000 draws per setting")
    for i,name in enumerate(["M7\nGPPI","Tight\nGPPI","Exact\nHT","Exact\nGPPI"]):
        label(fig,x+1.16+i*.565,4.685,name,7.05,SLATE,True,"center")
    for group, (top, data, title, event, series) in enumerate([
        (4.98, ORION,"Orion   ·   measured CD3   ·   U < 0","event2_prob",
         [("D   8–20",A8,"D","youden_raw"),("D   0–20",C0,"D","youden_raw"),("mSIGHT",C0,CONTACT,"youden_raw")]),
        (6.115, ALL,"T–B   ·   virtual CD3 mSIGHT   ·   L > proxy","event1_prob",
         [("Top-k*",C0,CONTACT,"top_k"),("OOF",C0,CONTACT,"youden_z"),("Half-count",C0,CONTACT,"half_count")])]):
        label(fig,x,top,title,7.55,INK,True)
        model = "actual_T" if group==0 else "vm_CD3"
        ax = axes(fig,x,top+.115,3.18,.80,plain=True)
        ax.set(xlim=(0,3.18),ylim=(0,3))
        for i,(name,graph,est,rule_name) in enumerate(series):
            gp = setting(cohort,data,graph,est,model,rule_name)[event]
            ht = setting(cohort,data,graph,est,model,rule_name,HT)[event]
            vals = [gp.E_m7, gp.E_m7_tight, ht[OPT], gp[OPT]]
            ax.text(0,2.5-i,name,va="center",fontsize=7.45,color=SLATE)
            for j,(v,color) in enumerate(zip(vals,[MIST,GOLD,BLUE,TEAL])):
                mid = 1.16+j*.565
                ax.add_patch(Rectangle((mid-.244,2.10-i),.488,.81,fc=TINT,ec="none"))
                ax.add_patch(Rectangle((mid-.244,2.10-i),.488*v,.14,fc=color,ec="none"))
                ax.text(mid,2.60-i,f"{100*v:.1f}",ha="center",va="center",fontsize=7.5,
                        weight="bold" if j==3 else "normal",color=TEAL if j==3 else INK)
    label(fig,x,7.225,"Rates (%)   ·   *oracle counts   ·   mSIGHT at 0–20 µm",7.0)
    label(fig,x,7.405,"Support alone gives 100% for Orion D at 0–20 µm.",7.5,TEAL,True)
    label(fig,x,7.575,"Exact EB also changes the slope grid and GPPI mixture.",7.0)


def crc_rows():
    data = table("m8_contrast_recovery")
    return data[(data.design=="cohort") & (data.model=="projected_T") & (data.contrast!= "LUSC_vs_LUAD")]


def example_intervals(rows):
    """Reproduce draw 1 of M8, never infer CI endpoints from a mean width.

    Use M8's original signed arms, patient order, predictor and sampling streams.
    Only the first mask and order are needed, shared between rules within a contrast.
    """
    graphs = m8.m5.load_graphs()
    fields = graphs[A8]
    folds,preds = m8.m5.predict(fields)
    labels = m8.real_labels(fields,folds,preds)
    ids = sorted(range(len(fields)),key=lambda i:(fields[i].study,fields[i].patient,fields[i].core,fields[i].field))
    cols = [0]+[1+m8.REAL.index(("projected_T",rule_name,0)) for rule_name in ("youden_z","top_k")]
    samples = {}
    for (graph,estimand), subset in rows.groupby(["graph","estimand"]):
        pop = m7.population(m7.ALL,[graphs[graph][i] for i in ids])
        ep = m7.endpoint([],pop,graph,estimand,[m8.REAL[i-1] for i in cols[1:]],
                         [labels[i][:,cols] for i in ids])
        arms = {c.name:c for c in m8.comparisons(ep) if c.design=="cohort"}
        bounds = {}
        for name,block in subset.groupby("contrast"):
            c = arms[name]
            for idx in c.ids:
                if idx not in bounds:
                    bounds[idx] = m9.tight_graph_support(pop.fields[idx],estimand)
            a, values, tight = m8.reflect(c.weights,ep.values[c.ids],np.array([bounds[i] for i in c.ids]))
            p = m7.probabilities(a,pop.n[c.ids],pop.study[c.ids],.2)
            tag = (name,c.design,.2)
            keep = np.random.default_rng(seed(("m8roi",tag))).random(len(p)) < p
            order = np.random.default_rng(seed(("m8order",tag))).random(len(c.starts)).argsort()
            for idx,row in block.iterrows():
                y = values[:,0]
                x = values[:,1 if row.rule=="youden_z" else 2]
                assert np.allclose([a@y,a@x],[row.delta_true,row.delta_pred],rtol=0,atol=1.e-10)
                lo,hi = m9.exact_eb_evalue_ci(y,a,p,tight,keep,x,c.starts,order,method=OPT)
                b = m7.roi_beta(y,x,a,p,keep[None,:],c.starts,order[None,:])*x
                est = m7.roi_estimate(y,a,p,keep[None,:],b)[0][0]
                assert lo<=hi
                samples[idx] = 100*np.array([lo,est,hi])
    return samples


def forest_data():
    data = crc_rows()
    design = [(CRC,A8,"D","youden_z","CRC   D 8–20   OOF"),
              (CRC,A8,"D","top_k","CRC   D 8–20   top-k*"),
              (CRC,C0,"D","youden_z","CRC   D 0–20   OOF"),
              (CRC,C0,CONTACT,"youden_z","CRC   mSIGHT   OOF"),
              ("PT_vs_LN_benign",A8,"D","youden_z","PT vs benign LN"),
              ("LN_met_vs_LN_benign",A8,"D","youden_z","Met. vs benign LN"),
              ("PT+LN_met_vs_LN_benign+LN_met_adjacent",A8,"D","youden_z","Tumor vs tumor-free")]
    matched = [one(data,contrast=name,graph=g,estimand=est,rule=rule_name,f=.2)
               for name,g,est,rule_name,_ in design]
    frame = pd.DataFrame(matched)
    frame["label"] = [spec[-1] for spec in design]
    return frame


def forest(fig):
    x = .25
    head(fig,x,8.195,"i","HistoPlexer contrasts after 20% whole-ROI verification",
         "CRC   ·   Schürch front minus Orion bulk (25 vs 21 patients)      |      Haist   ·   D at 8–20 µm")
    rows = forest_data()
    ci = example_intervals(rows)
    for off,txt,col,mk in [(0,"Proxy",RED,"s"),(.79,"Truth",JADE,"D"),(1.52,"GPPI mean",TEAL,"o")]:
        key(fig,x+off-.07,8.66,txt,col,mk)
    key(fig,2.85,8.66,"GPPI draw 1 and 95% exact EB CI",BLUE,"o",7.15,True,"-")
    ax = axes(fig,1.70,8.88,2.74,1.95,grid="x")
    ax.set(xlim=(-7,24),ylim=(-.58,6.59),xticks=[-5,0,5,10,15,20],yticks=[])
    ax.spines["left"].set_visible(False)
    ax.axvline(0,color=SLATE,ls="--",lw=.95)
    ax.axhspan(2.5,6.56,color=P["CERULEAN_LT"],alpha=.33,zorder=-1)
    ax.axhline(2.5,color=LINE,lw=.65)
    for k,(idx,row) in enumerate(rows.iterrows()):
        y = 6-k
        lo,est,hi = ci[idx]
        ref,raw,mean = np.array([row.delta_true,row.delta_pred,row.gppi_mean])*100
        assert ax.get_xlim()[0] < min(raw,lo) and max(ref,hi) < ax.get_xlim()[1]
        ax.text(-.045,y,row.label,transform=ax.get_yaxis_transform(),ha="right",va="center",
                color=SLATE,fontsize=7.15)
        ax.plot([raw,mean],[y+.175,y+.175],color=LINE,lw=1.4)
        dot(ax,raw,y+.175,RED,"s",21)
        dot(ax,mean,y+.175,TEAL,size=21)
        dot(ax,ref,y-.085,JADE,"D",18)
        ax.hlines(y-.305,lo,hi,color=BLUE,lw=1.05)
        ax.vlines([lo,hi],y-.385,y-.225,color=BLUE,lw=.85)
        dot(ax,est,y-.305,BLUE,size=10,hollow=True)
        ax.text(1.045,y+.12,f"{raw:+.2f}".replace("-","−")+ARROW+f"{mean:+.2f}",va="center",
                transform=ax.get_yaxis_transform(),fontsize=7.25,color=INK,weight="bold")
        ax.text(1.045,y-.235,f"Truth {ref:+.2f}".replace("-","−"),va="center",
                transform=ax.get_yaxis_transform(),fontsize=6.95,color=JADE)
    label(fig,x,11.095,"Contrast (pp)   ·   patient-OOF youden_z unless *oracle top-k   ·   mSIGHT at 0–20 µm",7.1)
    bio = one(table("m8_biological_contrasts"),contrast=CRC,graph=A8,estimand="D",
              model="projected_T",rule="youden_z",design="cohort")
    assert not bio.significant_opposite and np.isclose(bio.delta_true,rows.iloc[0].delta_true)
    label(fig,x,11.285,f"CRC site, assay and cohort vary together. Measured D at 8–20 µm has Holm P = {bio.p_true_holm:.3f}.",7.1)
    label(fig,x,11.475,"The CI describes draw 1. Means use all 10,000 draws. Haist arms share patients.",7.05,SLATE)


def rates(fig):
    x=5.83
    head(fig,x,8.195,"j","Bias detection and direction recovery",
         "CRC   ·   D at 8–20 µm   ·   patient-OOF youden_z unless marked")
    sub = crc_rows().query("contrast==@CRC and graph==@A8 and estimand=='D'")
    ht = table("m8_verification_checks").dropna(subset=["ht_eb_opt_width"])
    gp = sub[sub.rule=="youden_z"].set_index("f")
    ref = ht[ht.rule=="youden_z"].set_index("f")
    oracle = sub[sub.rule=="top_k"].set_index("f")
    key(fig,x-.06,8.66,"20% budget",BLUE,"o")
    key(fig,x+1.17,8.66,"30% budget",TEAL,"D")
    label(fig,x+2.51,8.66,"*oracle top-k",7.1)
    rows = [("M7",gp,"e"),("Quadratic EB",gp,"eb"),("Exact HT",ref,"ht_eb_opt"),
            ("Exact GPPI",gp,"eb_opt"),("Wald",gp,"wald")]
    for j,(metric,name) in enumerate([("bias_detection","Exclude proxy (%)"),
                                      ("sign_recovery","Correct sign (%)")]):
        left = x+.96+1.505*j
        label(fig,left+.65,8.92,name,7.45,INK,True,"center")
        ax = axes(fig,left,9.035,1.30,1.685)
        ax.set(xlim=(-5,105),ylim=(-.56,4.52),xticks=[0,50,100],yticks=[])
        ax.spines["left"].set_visible(False)
        for i,(method,frame,prefix) in enumerate(rows):
            y = 4-i
            if j==0:
                ax.text(-.09,y,method,fontsize=7.2,va="center",ha="right",transform=ax.get_yaxis_transform(),
                        weight="bold" if i in (2,3) else "normal",color=TEAL if i in (2,3) else SLATE)
            pair = (frame.loc[[.2,.3],prefix+"_"+metric].to_numpy()*100).round(6)
            ax.hlines(y+.18,0,100,color=GRID,lw=1.35)
            ax.hlines(y+.18,*pair,color=MIST,lw=1.4)
            dot(ax,pair[0],y+.18,BLUE,size=25)
            dot(ax,pair[1],y+.18,TEAL,"D",20)
            rates = [f"{v:.2f}" if 0<v<.2 else f"{v+1e-9:.1f}" for v in pair]
            ax.text(50,y-.225,"   /   ".join(rates),fontsize=7.25,ha="center",va="center",
                    color=INK,weight="bold" if i in (2,3) else "normal")
    label(fig,x,11.06,"20%   ·   HT and GPPI have similar power and 99.8% coverage",7.45,TEAL,True)
    label(fig,x,11.255,f"20% quadratic EB*   {oracle.at[.2,'eb_bias_detection']:.1%} bias   /   {oracle.at[.2,'eb_sign_recovery']:.1%} direction",7.1)
    label(fig,x,11.45,f"Wald coverage   {gp.at[.2,'wald_coverage']:.1%} OOF   ·   {oracle.at[.2,'wald_coverage']:.1%} top-k*   (<95%)",7.3,RED,True)
    assert np.isclose(ref.at[.2,"ht_eb_opt_coverage"],gp.at[.2,"eb_opt_coverage"])


def calibration(fig,cohort,units):
    x=10.03
    head(fig,x,8.195,"k","Coverage of 95% intervals","Minimum empirical coverage (%)")
    for off,m,col,mk in [(0,"M7",MIST,"o"),(.68,"Exact EB",TEAL,"D"),(1.82,"Wald",RED,"s")]:
        key(fig,x+off-.06,8.66,m,col,mk)
    ax = axes(fig,x+.62,8.91,2.21,1.83,grid="x")
    ax.set(xlim=(29,103),xticks=[30,50,70,95],ylim=(-.52,3.48),yticks=[])
    ax.spines["left"].set_visible(False)
    ax.axvspan(95,103,color=P["TEAL_LT"],zorder=-2)
    ax.axvline(95,color=SLATE,lw=.85,ls="--")
    for i,(name,df) in enumerate([("All 112",cohort[cohort.dataset==ALL]),("Orion",cohort[cohort.dataset==ORION]),
                                   ("Single\nT–B",units[(units.dataset==ALL)&(units.f==.2)]),
                                   ("Single\nlung",units[(units.dataset==LUNG)&(units.f==.2)])]):
        y=3-i
        v=df.groupby("ci").coverage.min()*100
        ax.text(-.05,y,name,transform=ax.get_yaxis_transform(),ha="right",va="center",
                fontsize=7.15,color=SLATE)
        ax.hlines(y,v.Wald,100,color=LINE,lw=1.5)
        dot(ax,v.Wald,y,RED,"s",25)
        dot(ax,v.E_m7,y+.16,MIST,size=19)
        dot(ax,v[OPT],y-.155,TEAL,"D",21)
        right = v.Wald<65
        ax.text(v.Wald+(3 if right else -3),y+.17,f"{v.Wald+1e-8:.1f}%",ha="left" if right else "right",
                va="center",fontsize=7.35,color=RED,weight="bold")
    label(fig,x,11.055,"Cohorts at 10–30%   ·   single units at 20%",7.05)
    label(fig,x,11.25,f"All budgets   ·   exact EB ≥{units[units.ci==OPT].coverage.min():.2%} per unit",7.25,TEAL,True)
    label(fig,x,11.45,"Empty sets count as misses and give no direction.",7.05)


def route_a(fig, joint, cost):
    x = .25
    checks = table("m10_exact_checks")
    a = joint[joint.route=="A"]
    assert a[~a.oracle].finite_rank_fraction.max()==0 and a[~a.oracle].stage1_stop.max()==0
    head(fig,x,12.06,"l","Route A joint error and the cost of splitting α",
         "Maximum joint error (%)   ·   5% family-wise bound per design")
    vals = [checks[checks.check=="A_exact_joint_miss"].value.max(),
            *[a[a.scope==s].max_joint_error.max() for s in ["heldout_fold","pooled_oof"]]]
    ax = axes(fig,x+.94,12.48,2.83,.65,plain=True)
    ax.set(xlim=(-.1,5.15),ylim=(-.5,2.55))
    for i,(v,name,color) in enumerate(zip(vals,["Enumeration","Test fold","Pooled OOF"],[SLATE,TEAL,BLUE])):
        ax.hlines(2-i,0,5,color=GRID,lw=2.7)
        ax.hlines(2-i,0,v*100,color=color,lw=2.7)
        dot(ax,v*100,2-i,color,size=33)
        ax.text(-.16,2-i,name,ha="right",va="center",fontsize=7.3,color=SLATE)
        ax.text(v*100+.21,2-i,f"{100*v:.2f}%",color=color,weight="bold",fontsize=7.55,va="center")
    ax.axvline(5,color=RED,lw=1,ls="--")
    ax.text(4.85,1,"5% cap",ha="right",va="center",color=RED,weight="bold",fontsize=7.5)
    rule(fig,x,4.1,13.245)
    label(fig,x,13.405,"20% pooled OOF   ·   mean width cost vs 40 per tail",7.8,INK,True)
    prices = cost[(cost.scope=="pooled_oof") & (cost.f==.2) & (cost.budget_mode=="total_error_pooled")
                  & (cost.route=="A") & cost.model.isin(["actual_T","vm_CD3","projected_T"])]
    assert len(prices)==40
    for i,(a1,a2,threshold) in enumerate([(.01,.04,50),(.025,.025,80)]):
        y = 13.68+i*.39
        label(fig,x,y,f"({a1:g}, {a2:g})",7.5,INK,True)
        label(fig,x,y+.145,f"{threshold} per tail",7.0)
        q = prices[(prices.alpha1==a1)&(prices.alpha2==a2)&(prices.cutoff_per_tail==threshold)]
        for j,(data,name,color) in enumerate([(ALL,"All 112",BLUE),(ORION,"Orion",TEAL)]):
            pct = q[q.dataset==data].price_pct
            assert len(pct)==10
            yy=y+j*.15
            label(fig,x+1.06,yy,name,6.95)
            bar = axes(fig,x+1.57,yy-.04,1.52,.08,plain=True)
            bar.set(xlim=(0,14),ylim=(0,1))
            bar.barh(.5,14,height=1,fc=GRID)
            bar.barh(.5,pct.mean(),height=1,fc=color)
            label(fig,x+3.20,yy,f"+{pct.mean():.2f}%",7.4,color,True)
    label(fig,x,14.50,"No non-oracle Route A stop. The calibration ranks were unavailable.",7.1)
    label(fig,x,14.69,"Orion overlaps the 112 patients. OOF is retrospective.",7.1)
    label(fig,x,14.875,"Each width comparison uses the same masks and population.",7.0)


def savings(fig, joint, cost):
    x = 4.38
    head(fig,x,12.06,"m","Can early decisions save verification?",
         "Route B   ·   expected cells saved vs 20%   ·   T–B   ·   0–20 µm")
    sub = cost[(cost.scope=="pooled_oof")&(cost.f==.2)&(cost.alpha1==.025)]
    tb = sub[(sub.dataset==ALL)&(sub.graph==C0)]
    b = tb[tb.route=="B"]
    conf = b[b.budget_mode=="total_error_pooled"]
    real = conf[conf.model.isin(["vm_CD3","projected_T"])]
    true = b[(b.model=="sim_98") & b.oracle]
    sim = conf[conf.model=="sim_98"]
    assert len(true)==2 and real.saved_pct.max()==0
    ax = axes(fig,x+1.45,12.49,2.53,.79,plain=True)
    ax.set(xlim=(-2,72),ylim=(-.5,3.5))
    for i,(name,v,col) in enumerate([
        ("Virtual · conformal",real.saved_pct.max(),MIST),
        ("98% iid · conformal",one(sim,rule="iid").saved_pct,BLUE),
        ("98% iid · exact",one(true,rule="iid").saved_pct,TEAL),
        ("98% spatial · exact",one(true,rule="spatial_corr").saved_pct,TEAL)]):
        y = 3-i
        ax.text(-3,y,name,ha="right",va="center",fontsize=7.3,color=SLATE)
        ax.hlines(y,0,55,color=GRID,lw=3.25)
        ax.hlines(y,0,v,color=col,lw=3.25)
        dot(ax,v,y,col,size=21)
        ax.text(v+3,y,(f"{v:.1f}%" if v>1 else f"{v:.2f}%" if v else "0%"),fontsize=7.55,
                color=col,weight="bold",va="center")
    rule(fig,x,8.48,13.395)
    c = tb[(tb.route=="C") & tb.oracle & (tb.model=="sim_98")]
    assert len(c)==2 and np.allclose(c.saved_pct,0)
    label(fig,x,13.55,"Route C vs B   ·   98% simulation   ·   exact FP/FN budgets",7.6,INK,True)
    for k,(metric,desc) in enumerate([("C_tightening_pct","interval width"),("C_power_gain_pp","power to detect direction")]):
        v = c[metric]
        txt = f"−{v.min():.1f} to −{v.max():.1f}%" if k==0 else f"+{v.min():.1f} to +{v.max():.1f} pp"
        label(fig,x+k*2.14,13.815,txt,10.2,TEAL if k==0 else BLUE,True)
        label(fig,x+k*2.14,14.015,desc+" vs B",7.15)
    lung = sub[(sub.route=="A")&sub.oracle&(sub.dataset==LUNG)&sub.model.isin(["sim_95","sim_98"])]
    assert len(lung)==4 and (lung.n_predictors==30).all() and (lung.n_with_s2==0).all()
    label(fig,x,14.245,"Lung 95/98%   ·   exact Route A skipped sampling in 30/30 draws.",7.2,INK,True)
    label(fig,x,14.435,"Route C reallocates the budget. Exact savings are retrospective limits.",7.1)
    example = joint[(joint.dataset==ALL)&(joint.graph==A8)&(joint.model=="sim_95")&
                    (joint.rule=="iid")&(joint.scope=="pooled_oof")&(joint.alpha1==.025)&
                    (joint.budget_mode=="total_error_pooled")&(joint.f==.2)&joint.route.isin(["B","C"])]
    assert len(example)==2 and np.allclose(example.any_wrong_decision,11/30) and (example.s2_wrong_sign==0).all()
    label(fig,x,14.65,"Marginal B/C   ·   11/30 draws had a wrong lock (95% iid, 8–20 µm).",7.12,RED,True)
    label(fig,x,14.84,"No cohort guarantee for B/C. Splits in this panel are 0.025 / 0.025.",7.05)


def boundary(fig,cohort,units):
    x = 8.78
    head(fig,x,12.06,"n","Detection depends on the scale of inference",
         "Exact EB   ·   GPPI   ·   segregation detection (U < 0) when D < 0")
    single = units[units.ci==OPT]
    assert len(single)==1710
    for i,(data,name,color) in enumerate([(ALL,"T–B",BLUE),(LUNG,"Lung 95% iid",TEAL)]):
        xx = x+.35+i*2.075
        label(fig,xx+.80,12.535,name,7.75,color,True,"center")
        ax = axes(fig,xx,12.695,1.645,1.02,grid="y")
        ax.set(xlim=(8,32),ylim=(-5,105),xticks=[10,20,30],yticks=[0,50,100])
        for j,t in enumerate([cohort,units]):
            s = t[(t.ci==OPT)&(t.method==GPPI)&(t.dataset==data)&(t.estimand=="D")&(t.theta_true<0)]
            if data==LUNG:
                s = s[(s.model=="sim_95") & (s.rule=="iid")]
            p = s.groupby("f").event2_prob.mean()*100
            ax.plot(p.index.to_numpy()*100,p.to_numpy(),color=color,lw=1.7,marker="o" if j==0 else "s",
                    ms=4.6,ls="-" if j==0 else "--",mfc=color if j==0 else WHITE)
            if j==1:
                assert len(s[s.f==.2])==(236 if data==ALL else 20)
                rate = f"{p.at[.2]:.3f}%" if data==ALL else f"{p.at[.2]:.2f}%"
                ax.annotate(rate,(20,p.at[.2]),xytext=(21,9 if data==ALL else 15),ha="center",
                            textcoords="offset points",color=color,weight="bold",fontsize=7.5,
                            arrowprops=dict(arrowstyle="-",color=color,lw=.8,shrinkB=3))
    key(fig,x-.05,14.045,"Cohort",SLATE,ls="-")
    key(fig,x+1.01,14.045,"Single unit",SLATE,"s",hollow=True,ls="--")
    label(fig,x+2.36,14.045,"Cell budget (%)",7.25)
    q = single[(single.dataset==ALL)&(single.f==.2)]
    assert len(q)==530 and (q.event2_prob==0).sum()==498
    label(fig,x,14.265,"20%   ·   mean over 236 negative T–B settings or 20 negative lung cores.",7.1)
    label(fig,x,14.455,"Across HT and GPPI, 498/530 T–B settings had no detections.",7.15,INK,True)
    label(fig,x,14.65,f"Median width fell {single.width_reduction_vs_m7_pct.median():.1f}% vs M7 across 1,710 settings (coverage ≥{single.coverage.min():.2%}).",7.1)
    label(fig,x,14.84,"The 530 settings reuse 53 patients. Cohort rates do not apply to individuals.",7.0)


def build6(niche):
    fig = plt.figure(figsize=(13.2,15), dpi=300, facecolor=WHITE)
    chapter(fig,.195,1,r"WHOLE-ROI SAMPLING ($r=1$) & THE EXACT OBSERVED-RESIDUAL MARTINGALE   ·   $R(s)$ AND $E_{\rm eb\_opt}$",BLUE)
    chapter(fig,3.735,2,"SPATIAL COUPLING, E-VALUE SHARPENING & THE CONTRIBUTION OF GRAPH-PPI",TEAL)
    chapter(fig,7.815,3,"RECOVERY OF BIOLOGICAL CONTRASTS & FINITE-SAMPLE COVERAGE",GOLD)
    chapter(fig,11.685,4,"END-TO-END ERROR CONTROL WITH α-SPLITTING & LIMITS OF SINGLE-UNIT INFERENCE",JADE)
    cohort = table("m9_width_power_comparison")
    units = table("m9_single_unit_comparison")
    exact, mc = table("m7_exact_efficiency"), table("m7_recovery_coverage")
    joint, cost = table("m10_joint_summary"), table("m10_budget_savings")
    sampling(fig,niche)
    martingale(fig)
    coupling(fig,exact,mc)
    sharpening(fig,cohort)
    paired_width(fig,cohort,exact,mc)
    detection(fig,cohort)
    forest(fig)
    rates(fig)
    calibration(fig,cohort,units)
    route_a(fig,joint,cost)
    savings(fig,joint,cost)
    boundary(fig,cohort,units)
    return fig


def export(fig, stem):
    overlaps = ms.audit_text_overlaps(fig)
    print(f"{stem}: audit_text_overlaps(fig) = {len(overlaps)}",flush=True)
    assert not overlaps, overlaps[:12]
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"{stem}.{ext}",dpi=300,facecolor=WHITE,bbox_inches="tight",pad_inches=0.14)
    w,h = fig.canvas.get_width_height()
    print(f"{stem}: {w} x {h} px at 300 dpi | PNG + PDF",flush=True)
    plt.close(fig)


def main():
    style()
    niche,_ = m6.load_niche()
    export(build5(niche),"NM_MainFig5_active_lung")
    export(build6(niche),"NM_MainFig6_recover_sharpened_joint")


if __name__ == "__main__":
    main()

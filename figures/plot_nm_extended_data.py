"""Nature Methods Extended Data 1–4. Read the frozen tables and replay M9 in memory."""
from __future__ import annotations


from decimal import Decimal, ROUND_HALF_UP

import main_fig_style as ms
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from certify_then_recover import evalue_sharpening as m9
from certify_then_recover import multigraph_msight as m5
from certify_then_recover import recover_gppi as m7

OUT = ms.RESULTS / "nature_figures"
STEMS = ("NM_EDFig1_exact_verification", "NM_EDFig2_m9_eb_opt_theory",
         "NM_EDFig3_m8_contrasts_regions", "NM_EDFig4_m10_joint_ablation")
SIZE = (12.2, 9.6)
W, H = (72 * dimension for dimension in SIZE)
PW = (W - 2 * 21 - 2 * 24) / 3
P = ms.PAL
INK, SLATE, MIST, LIGHT = (P[k] for k in ("INK", "SLATE", "MIST", "HAIRLINE"))
BLUE, TEAL, RED, GOLD, INDIGO, JADE = (P[k] for k in
                                    ("CERULEAN", "TEAL", "CORAL", "MARIGOLD", "INDIGO", "JADE"))
ANN, CLIN, KNN = "annulus_8_20", "clinical_0_20", "sym_6nn"
GRAPHS = {ANN: "8–20 µm", CLIN: "0–20 µm", KNN: "Sym. 6-NN"}
COHORTS = ("Haist", "Orion", "Schurch")
ALL, ORION, LUNG = "All_112pts", "Orion_21pts", "Lung_20cores"
GPPI, HT, OPT = "coupled_GPPI", "coupled_HT_no_AI", "E_eb_opt"
TOTAL, ORACLE = "total_error_pooled", "exact_fpfns"
BUDGETS = (.1, .2, .3)


def configure():
    ms.set_editorial_style()
    # Apple's Helvetica.ttc triggers fontTools warnings during subsetting.
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]


def table(name, cols=None):
    return pd.read_csv(ms.RESULTS / ("m" + name + ".csv" + (".gz" if name in {
        "1_radius", "2_field_bounds", "5_multigraph_fields", "5_msight_ftb_bounds",
        "6_active_audit_patients", "6_niche_audit_cores", "6_niche_fields",
        "9_single_unit_comparison"} else "")), usecols=cols, float_precision="round_trip")


def tint(color, strength):
    return 1 - (1 - np.array(to_rgb(color))) * strength


def signed(x, places=2):
    return f"{x:+.{places}f}".replace("-", "−")


def pct1(x):
    return str((Decimal(str(x)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def tracks(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)
    return ax


def dots(ax, x, y, color, size=26, marker="o", **kwargs):
    ax.scatter(x, y, s=size, marker=marker, facecolor=color, edgecolor="white",
               linewidths=.6, zorder=4, **kwargs)


def rows(ax, names, space=.6):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 1 + space, -space)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    tracks(ax, "x")


class Panel:
    """Local coordinates in points, measured from the top left of a panel."""

    def __init__(self, fig, i, title, sub):
        self.fig = fig
        self.x = 21 + (PW + 24) * (i % 3)
        self.y = 38 + (i // 3) * 338
        self.text(0, 6, "abcdef"[i], 12.5, INK, True)
        self.text(16, 6, title, 9.6, INK, True)
        self.text(0, 23, sub, 7.8)

    def xy(self, x, y):
        return (self.x + x) / W, 1 - (self.y + y) / H

    def ax(self, x, y, w, h):
        return self.fig.add_axes((*self.xy(x, y + h), w / W, h / H))

    def text(self, x, y, label, size=7.6, color=SLATE, bold=False, align="left"):
        return self.fig.text(*self.xy(x, y), label, color=color, fontsize=size, ha=align,
                             va="center", fontweight="bold" if bold else "normal")

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(Rectangle(self.xy(x, y+h), w/W, h/H, linewidth=0,
                                      transform=self.fig.transFigure, facecolor=color, zorder=0))

    def key(self, x, y, label, color, marker="o", size=7.5):
        self.fig.add_artist(Line2D(*[[v] for v in self.xy(x+3, y)], transform=self.fig.transFigure,
                                  marker=marker, markersize=4.6, markeredgewidth=0,
                                  linestyle="none", color=color, zorder=5))
        self.text(x+10, y, label, size, SLATE)

    def foot(self, a, b, color=INK):
        self.rect(0, 256, PW, .55, LIGHT)
        self.text(0, 268, a, 8, color, True)
        self.text(0, 282, b, 7.6)


def plate(num, chapters, headings):
    fig = plt.figure(figsize=SIZE, dpi=300)
    return fig, [Panel(fig, i, *pair) for i, pair in enumerate(headings)]


def newman_error():
    """Independent integer edge-count formula, avoiding cancellation in 1 − sum(a²)."""
    graphs = m5.load_graphs()
    _, preds = m5.predict(graphs[ANN])
    errors = []
    for fields in graphs.values():
        for g, pred in zip(fields, preds, strict=True):
            for y in (g.y_true, *(pred[key] for key in m5.NONORACLE)):
                u, v = y[g.edges_u], y[g.edges_v]
                aa = int(np.count_nonzero((u == 0) & (v == 0)))
                bb = int(np.count_nonzero((u == 1) & (v == 1)))
                ab = g.m - aa - bb
                den = (2*aa + ab)*(2*bb + ab)
                if den:
                    r = (4*aa*bb - ab**2) / den
                    errors.append(abs(r - m5.mixing(g, y)["r"]))
    assert len(errors) == 12272 and max(errors) < 3e-14
    return max(errors)


def crossing_scores(terms, support, truth):
    """M = min over theta in support of max(E+, E−), independently of _invert."""
    def tails(index, theta):
        # Capping very large summands only affects comparisons far above the cutoff.
        return [w @ np.exp(np.minimum(z[:, index] - t[:, None]*theta, 50.))
                for t, z, w in terms]

    # If the truth already gives both tails <=30, M cannot be near 40.
    hi_score = np.maximum(*tails(slice(None), truth))
    idx = np.flatnonzero(hi_score > 30)
    if len(idx):
        lo, hi = (np.full(len(idx), v) for v in support)
        for _ in range(45):
            mid = (lo+hi)/2
            pos, neg = tails(idx, mid)
            lo, hi = np.where(pos > neg, mid, lo), np.where(pos > neg, hi, mid)
        hi_score[idx] = np.maximum(*tails(idx, (lo+hi)/2))
    return hi_score


def replay_empty_sets(opt):
    """Recover masks and counts using M7 samples, M9 factors and a minimax test."""
    keys = ["dataset", "graph", "estimand", "f", "model", "rule", "method"]
    ref = opt.set_index(keys, verify_integrity=True)
    counts = np.zeros(len(ref), dtype=int)
    totals = np.zeros_like(counts)
    maxima = np.zeros(len(ref))
    masks = {}
    endpoints = m7.load_endpoints([])
    m9._tighten(endpoints, [])
    for ep in endpoints:
        pop, a, y = ep.pop, ep.pop.a, ep.y
        for f in BUDGETS:
            p = pop.design(f)
            support = m9._support(y, a, p, ep.tight)
            for sim in ([False, True] if pop.name == LUNG else [False]):
                settings = [(k, c) for k, c in m7.settings(ep)
                            if pop.name != LUNG or (k != m7.PURE) == sim]
                arms = [(None, [])] + [(k, c) for k, c in settings if len(c)]
                for rep, offset, size in m7.batches(30000 if sim else 10000, m7.REPS if sim else 1):
                    tag = pop.name, f, "simulation" if sim else "real", offset
                    keep = m7.rng("roi", *tag).random((size, len(y))) < p
                    order = m7.rng("order", *tag).random((size, len(pop.starts))).argsort(axis=1)
                    for key, cols in arms:
                        if key is None:
                            b = np.zeros((1, len(y)))
                            paired = [k for k, c in settings]
                        else:
                            x = ep.values[:, cols[rep]]
                            b = m7.roi_beta(y, x, a, p, keep, pop.starts, order)*x
                            paired = [key]
                        terms = m9._new_terms(y, a, p, ep.tight, keep, b, (OPT,))[OPT]
                        score = crossing_scores(terms, support, a @ y)
                        hit = np.flatnonzero(score > 40.)
                        for i in hit:
                            mask = (pop.name, np.packbits(keep[i]).tobytes())
                            masks.setdefault(mask, []).extend([score[i]] * len(paired))
                        for k in paired:
                            row = (pop.name, ep.graph, ep.estimand, f, *k, HT if key is None else GPPI)
                            idx = ref.index.get_loc(row)
                            totals[idx] += size
                            counts[idx] += len(hit)
                            maxima[idx] = max(maxima[idx], score[score <= 40].max(initial=0))
    np.testing.assert_array_equal(totals, ref.n_mc)
    np.testing.assert_array_equal(counts, ref.empty_count)
    assert (len(masks), counts.sum(), totals.sum(), (counts > 0).sum()) == (10, 62, 1650000, 29)
    assert maxima[counts > 0].max() > 30
    return sorted(masks.values(), key=min), maxima[counts > 0].max(), maxima.max()


def active_checks():
    tests = table("6_bruteforce_checks")
    by = ["study", "regime", "budget_mode", "patient", "strategy", "random_seed_index"]
    edges = ["L_dual", "L_primal", "U_primal", "U_dual"]
    widths = ["W_dual", "W_primal"]
    keep = by + ["reveal_frac"] + edges + widths
    scans = pd.concat([table("6_"+name, keep) for name in ("active_audit_patients", "niche_audit_cores")])
    step = scans.sort_values("reveal_frac").groupby(by, dropna=False)[widths].diff()
    assert len(scans) == 66738 and not step.gt(1e-6).any().any()
    assert not (np.diff(scans[edges].to_numpy(), axis=1) < -1e-8).any()
    assert not (scans.W_primal > scans.W_dual + 1e-8).any()
    milp = tests.check.eq("milp_vs_brute")
    inversion = tests.check.eq("test_labels_inverted")
    assert tests.passed.all() and (milp.sum(), (~(milp | inversion)).sum(), inversion.sum()) == (120,100,60)
    assert tests.loc[milp, "max_abs_error"].max() == 0


def exact_figure(newman):
    fig, (a,b,c,d,e,f) = plate(1, [
        ("Stage 1    Graph identities and exact solver checks", "M1–M6"),
        ("Calibration sensitivity and unresolved extrema", "M3 v2  /  M5")], [
        ("Geary’s C across three graphs", "All finite values from 686 fields, without clipping"),
        ("Numerical and logic checks", "Maximum absolute error or number of violations"),
        ("Enumeration and runtime", "Exact small graphs and full-field radius searches"),
        ("Sensitivity to error correlation", r"M3 v2   ·   Additional certificates with L2 ($\rho_{\rm err}$) versus L1"),
        ("Real-cohort set coverage", "Patient-level coverage in 148 settings per cohort"),
        ("Unclosed extreme bounds", "Remaining primal–dual width gap for D and mSIGHT")])

    fields = table("5_multigraph_fields")
    ftb = table("5_msight_ftb_bounds")
    brute = table("5_msight_bruteforce")
    checks = table("1_solver_checks")
    assert checks.all_exact.all() and len(checks) == 98 and checks.n.max() == 14
    assert len(brute) == 980 and brute.max_err.max() < 2.65e-13
    active_checks()
    bounds = table("2_field_bounds")
    for prefix in ("fwd_", "inv_"):
        cols = [prefix+k for k in ("L_dual","L_primal","U_primal","U_dual")]
        assert len(bounds)==2744 and np.all(np.diff(bounds[cols], axis=1) >= -1e-8)
    ensemble = table("4_ensemble_certification").dropna(subset=["n_undecided"])
    states = ["n_certified_mixed", "n_certified_segregated", "n_proved_non_identifiable", "n_undecided"]
    assert len(ensemble)==45 and ensemble[states].sum(axis=1).eq(ensemble.patients).all()

    ax = tracks(a.ax(36, 42, 215, 178), "both")
    ax.plot([0, 2.7], [0, 2.7], "--", color=MIST, lw=1.05)
    for j, (graph, col) in enumerate(zip(GRAPHS, (BLUE, TEAL, GOLD))):
        group = fields[fields.graph == graph]
        data = []
        for subset, label in [(group.drop_duplicates(["study","field"]), "true"), (group, "pred")]:
            pair = subset[[s+"_"+label for s in ("C_geary","H","H_mix","D")]].dropna().to_numpy()
            data.append(pair)
        C, h, hm, D = np.vstack(data).T
        # geary_max_err was evaluated before the CSV round trip.
        residual = group.geary_max_err.max()
        np.testing.assert_allclose(D, hm*(C-1), rtol=0, atol=1e-15)
        assert len(C) == 4102 and residual <= 3.89e-16
        np.testing.assert_allclose(h/hm, C, rtol=0, atol=1e-13)
        ax.scatter(h/hm, C, s=[12, 6, 2.4][j], linewidths=0, alpha=.67, color=col)
        ax.plot(.065, .878-.079*j, marker="o", ms=4.5, color=col, transform=ax.transAxes)
        ax.text(.114, .878-.079*j, GRAPHS[graph], transform=ax.transAxes, fontsize=7.5, va="center")
        ax.text(.482, .878-.079*j, f"{residual*1e16:.2f}", transform=ax.transAxes,
                fontsize=7.5, ha="right", va="center", color=col, fontweight="bold")
    ax.text(.053,.965,r"Max. $|\Delta D|$  ($\times 10^{-16}$)", transform=ax.transAxes, fontsize=7.3,
            va="center", color=SLATE)
    ax.set(xlim=(-.085,2.8), ylim=(-.085,2.8), xticks=np.arange(0,2.6,.5), yticks=np.arange(0,2.6,.5),
           xlabel=r"Unlike-edge fraction  $H/H_{\rm mix}$", ylabel="Geary’s C")
    ax.text(.95,.135,r"$D=H_{\rm mix}(C-1)$", ha="right", transform=ax.transAxes, fontsize=8.5)
    a.foot("4,102 × 3 checks of the Geary identity", r"Maximum identity error $\leq 3.89\times 10^{-16}$ across all graphs.")

    labels = ["Variance", "Forward MILP", "Inverse MILP", "L0 budget", "L1 budget", "L2 budget",
              "Newman $r$", "mSIGHT · 980", "M2 order · 2,744", "M4 totals · 45", "Active MILP · 120", "Mismatch · 100",
              "Leakage tests · 60", "Widths · 66,738"]
    err = checks.filter(regex="_err$").max().to_numpy()
    assert err.max() < 7.80e-14
    errors = [*err, newman, brute.max_err.max(), 0., 0., 0., 0., 0., 0.]
    ax = b.ax(75, 38, 140, 186)
    rows(ax, labels)
    ax.set(xlim=(-18.86,-12.3), xticks=[-18.53,-17,-16,-15,-14,-13],
           xticklabels=["0*", *(rf"$10^{{{i}}}$" for i in range(-17,-12))])
    ax.set_xlabel("Absolute error (log scale)")
    for i, val in enumerate(errors):
        x = np.log10(val) if val else -18.53
        ax.plot([-18.53,-12.3],[i,i], color=P["GRID"],lw=.7,zorder=1)
        col = (BLUE if i<6 else INDIGO) if val else TEAL
        dots(ax,x,i,col,24,"o" if val else "D")
        value = f"{val:.2e}".replace("e-", "e−") if val else ("0.0" if i==10 else "0")
        ax.text(1.32,i,value,transform=ax.get_yaxis_transform(),fontsize=7.3,
                ha="right",va="center",color=col,fontweight="bold")
    ax.axvspan(-18.03,-17.72, color="white",zorder=2)
    for x in (-18.00,-17.83):
        ax.plot([x-.06,x+.06],[-.018,.018],transform=ax.get_xaxis_transform(),lw=.9,
                color=SLATE,clip_on=False,zorder=5)
    b.foot("0* denotes exact zero on the broken axis.", "All mismatches halted. No leakage under 60 label inversions.")

    r = table("1_radius", ["n","runtime_sec"])
    assert len(r) == 3430 and r.runtime_sec.gt(0).all()
    c.text(0,42,"Brute-force parity",8,INK,True)
    c.text(PW,42,"98/98 graphs   ·   n ≤ 14",7.7,BLUE,True,"right")
    ax = tracks(c.ax(41, 56, 211, 49))
    vals = checks.filter(regex="_err$").max(axis=1)
    offset = checks.groupby("n").cumcount()
    nrep = checks.groupby("n").n.transform("size")
    dots(ax,checks.n + .75*((offset+.5)/nrep-.5),vals*1e14,BLUE,11)
    ax.set(xlim=(3.5,14.5), xticks=range(4,15,2), ylim=(-.65,8.5), yticks=[0,4,8],
           ylabel="Max. error\n"+r"($\times 10^{-14}$)")
    c.text(0,131,"Radius searches",8,INK,True)
    c.text(PW,131,"686 fields × 5 label sets",7.7,TEAL,True,"right")
    ax = tracks(c.ax(41, 143, 211, 79))
    ax.scatter(r.n, r.runtime_sec, s=2.6, alpha=.27, lw=0, color=BLUE)
    bins = r.groupby((r.n-1)//16)[["n","runtime_sec"]].median()
    ax.plot(bins.n,bins.runtime_sec, "-o", c=TEAL,ms=3.4, mec="white", mew=.4, lw=1.4)
    ax.set(yscale="log", ylim=(8e-6,100), xlim=(0,197), xticks=[0,40,80,120,160,192],
           xlabel="Cells per field, n", ylabel="Time (s)")
    ax.set_yticks([1e-5,1e-3,.1,10],[r"$10^{-5}$",r"$10^{-3}$","0.1","10"])
    ax.yaxis.set_minor_locator(NullLocator())
    c.foot(r"Maximum error $<7.80\times10^{-14}$  ·  L0–L2 tested at n ≤ 12",
           "The teal line joins medians in 16-cell bins.")

    real, synth = table("3_conformal_summary"), table("3_accuracy_tiers")
    modes = ["worst_window", "size_aware", "total_error_window"]
    def increments(frame):
        tmp = frame.assign(count=(frame.cert_rate_pt*frame.n_patients).round().astype(int))
        wide = tmp.pivot(index=["study","model","rule","budget_mode"],columns="tier",values="count")
        change = (wide.L2_joint - wide.L1_joint).dropna()
        assert change.isin([0,1]).all()
        return change.reset_index(name="gain")
    actual, sim = map(increments, [real, synth])
    assert len(actual)==84 and len(sim)==96 and actual.gain.sum()==0 and sim.gain.sum()==2
    assert set(sim.loc[sim.gain>0,"study"]) == {"Schurch",ALL}
    d.text(0,42,"Settings gaining a certificate / eligible settings",7.7,INK,True)
    xs = [121,176,233]
    for xx, word in zip(xs, ("Worst","Size-aware","Total error")):
        d.text(xx,59,word,7.3,SLATE,True,"center")
    d.text(0,59,"Window rule",7.3,SLATE,True)
    groups = [(s.replace("Schurch","Schürch"),actual[actual.study==s]) for s in COHORTS]
    groups += [(f"{acc}%  {kind.split('_')[0]}",sim[sim.model==f"sim_{acc}_{kind}"])
               for acc in (85,90,95,98) for kind in ("iid","spatial_corr")]
    for i,(label, sub) in enumerate(groups):
        y = 75+14.65*i+(9 if i>2 else 0)
        d.text(0,y,label,7.7,SLATE)
        for xx, mode in zip(xs,modes):
            v = sub[sub.budget_mode==mode].gain
            gains = v.gt(0).sum()
            d.rect(xx-26,y-6.5,52,13, TEAL if gains else (P["CERULEAN_LT"] if i<3 else P["BG_TINT"]))
            d.text(xx,y,f"{gains}/{len(v)}",7.7,"white" if gains else SLATE, bool(gains),"center")
    d.text(0,248,"Synthetic rows use draw 0. Pooled rules have no L2 tier.",7.2)
    d.foot("L2 sensitivity analysis adds 0–1 certificate per setting.", "Only Schürch and the overlapping pooled sample gained one.")

    assert (len(real), (real.cov_set_pt<.9).sum()) == (444,49)
    for j,study in enumerate(COHORTS):
        vals = real.loc[real.study==study,"cov_set_pt"]*100
        dist = vals.value_counts().sort_index()
        col = ms.COHORT_PAL[study]
        e.text(24,42+j*66,study.replace("Schurch","Schürch"),8.1,INK,True)
        e.text(PW-4,42+j*66,f"{(vals<90).sum()}/148 below 90%",7.5,RED,True,"right")
        ax = tracks(e.ax(24,52+j*66,232,39))
        ax.bar(dist.index,dist.values,width=1.15,color=[RED if x<90 else col for x in dist.index])
        ax.axvline(90,color=SLATE,lw=.85,ls="--")
        ax.set(xlim=(65,101.5),ylim=(0,66),yticks=[0,30,60],xticks=[70,80,90,100])
        if j<2:
            ax.tick_params(labelbottom=False,bottom=False)
        else:
            ax.set_xlabel("Empirical set coverage (%)")
        if j==1:
            ax.set_ylabel("Settings", labelpad=1)
    e.foot("49/444 settings fell below 90% coverage.", "Minimum 68% for measured CD3 in Schürch (25 patients).")

    combos = [(src,graph,label,col) for src, prefix, graphs, colors in [
        (fields,"D",[ANN,CLIN,KNN],(BLUE,TEAL,GOLD)), (ftb,"mSIGHT",[ANN,CLIN],(INDIGO,RED))]
              for graph,col in zip(graphs,colors) for label in [prefix+"   "+GRAPHS[graph]]]
    ax = tracks(f.ax(35,42,219,101))
    nopen, total = 0, 0
    for j,(src,graph,label,col) in enumerate(combos):
        sub = src[src.graph==graph]
        assert not sub.status.str.contains("undecided").any()
        gap = np.sort(sub.loc[sub.solver_gap>1e-8,"solver_gap"])
        nopen += len(gap)
        total += len(sub)
        frac = np.arange(len(gap),-1,-1)*100/len(sub)
        ax.step(np.r_[0,gap], frac, where="post", color=col, lw=1.25)
        y=184+14.1*j
        f.key(7,y,label,col,"s",7.6)
        f.text(197,y,f"{len(gap):,} / {len(sub):,}",7.7,SLATE,False,"right")
        f.text(254,y,f"{frac[0]:.1f}%",7.7,col,True,"right")
    assert (nopen,total)==(9341,17150)
    ax.set(xlim=(-.02,1.62),ylim=(-2,73), xticks=[0,.4,.8,1.2,1.6],yticks=[0,20,40,60],
           xlabel="Primal–dual gap threshold",ylabel="Above threshold (%)")
    f.foot("0/17,150 signs undecided", r"9,341/17,150 extreme bounds remained open (gap $>10^{-8}$).")
    return fig


def export(fig, number):
    stem = STEMS[number-1]
    collisions = ms.audit_text_overlaps(fig)
    if collisions:
        raise ValueError(f"{stem}: {collisions[:5]}")
    renderer = fig.canvas.get_renderer()
    for _, artist in ms._iter_visible_texts(fig):
        box = artist.get_window_extent(renderer)
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError(f"Off page: {artist.get_text()}")
    assert fig.canvas.get_width_height() == (3660,2880)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        dest = OUT / f"{stem}.{ext}"
        if dest.is_symlink() or dest.parent.resolve() != ms.RESULTS.resolve() / "nature_figures":
            raise ValueError(f"Unexpected output path {dest}")
        fig.savefig(dest, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"{stem}  audit_text_overlaps(fig) = {len(collisions)}  PNG 3660 × 2880  PDF 12.2 × 9.6 in",
          flush=True)


def theory_figure(replay):
    fig, (a,b,c,d,e,f) = plate(2, [
        ("Stage 2    Observed-residual penalty and finite-sample checks", "M7  /  M9"),
        ("Interval width, empirical coverage and detection", "M9")], [
        ("Exact penalty and curvature", r"$R(s)=qs-\log[(1-q\,e^{-ps})/p]$     $q=1-p$"),
        ("Analytic and simulated uncertainty", "Standard errors for 150 finite, nonzero matched pairs"),
        ("Reconstruction of empty sets", r"$M=\min_{\theta}\max\{E_+(\theta),E_-(\theta)\}$  on the fixed support"),
        ("Seven interval constructions", "Width reduction relative to M7 over 117 settings"),
        ("When does GPPI narrow the interval?", r"$E_{\rm eb\_opt}$   ·   Width change, 100 × (GPPI / HT − 1)"),
        ("Patient and core intervals", "Median interval width for D   ·   1,710 single-unit settings")])

    colors = [BLUE, TEAL, GOLD, RED]
    upper = tracks(a.ax(36,56,215,74))
    lower = tracks(a.ax(36,153,215,70))
    s = np.arange(-84,351)/100
    for j, rate in enumerate((.1, .2, .3, .5)):
        col, q = colors[j], 1-rate
        a.key(6+65*j,42,f"p = {rate:.1f}",col)
        R = q*s - np.log1p(-q*np.expm1(-rate*s)/rate)
        K = np.divide(R,s**2,out=np.full_like(s,q/2),where=s!=0)
        assert (np.diff(K)<0).all()
        np.testing.assert_allclose(q*np.exp(-rate*s)+rate*np.exp(q*s-R), 1., atol=1e-14,rtol=0)
        upper.plot(s,q*s*s/2,ls=(0,(3,2)),lw=.9,color=col,alpha=.75)
        upper.plot(s,R,color=col,lw=1.45)
        lower.axhline(q/2,color=col,ls=(0,(3,2)),lw=.8,alpha=.8)
        lower.plot(s,K,color=col,lw=1.45)
        dots(lower,0,q/2,col,18)
    for ax in (upper,lower):
        ax.set(xlim=(-.85,3.5),xticks=[-.8,0,1,2,3])
        ax.axvline(0,color=LIGHT,lw=.85,zorder=0)
    upper.set(ylim=(-.22,5.8),yticks=[0,2,4],ylabel=r"Penalty  $R(s)$")
    lower.set(ylim=(0,1.62),yticks=[0,.5,1,1.5],ylabel=r"$K(s)=R(s)/s^2$",xlabel="Scaled residual, s")
    a.foot("K(s) decreases strictly and K(0) = q/2.",
           r"Dashed curves show $qs^2/2$ above and $q/2$ below.")

    checks7 = table("7_design_checks")
    checks9 = table("9_exact_checks")
    assert len(checks7)==54 and checks7.passed.all() and len(checks9)==473 and checks9.passed.all()
    assert checks9.query("check=='dense_and_derivative'").n.sum()==114810000
    assert checks9.query("check=='decimal55_enumeration'").max_error.max() <= 1.001e-54
    inv = checks9.query("check=='active_future_corruption'")
    assert inv.n.sum()==59520 and inv.diffs.eq(0).all()
    keys = "dataset graph estimand model rule f method".split()
    exact = table("7_exact_efficiency",keys+["se"])
    sim = table("7_recovery_coverage",keys+["se","n_mc"])
    t = exact.merge(sim, on=keys, suffixes=("_a","_mc"), validate="one_to_one")
    t = t[(t.se_a>0) & (t.n_mc>0) & np.isfinite(t.se_a) & np.isfinite(t.se_mc)]
    err = 100*(t.se_mc/t.se_a-1).abs()
    assert t.n_mc.value_counts().to_dict()=={10000:114,30000:36}
    assert (round(err.median(),2),round(err.max(),2))==(.44,1.49)
    ax = tracks(b.ax(35,54,218,139),"both")
    ax.plot([0,8.25],[0,8.25],lw=.95,ls="--",color=MIST)
    for i, (n,sub) in enumerate(t.groupby("n_mc")):
        col, marker = [(BLUE,"o"),(GOLD,"D")][i]
        b.key(6+131*i,41,f"{n:,} draws  (n = {len(sub)})",col,marker)
        dots(ax,100*sub.se_a,100*sub.se_mc,col,22,marker,alpha=.74)
    ax.set(xlim=(0,8.25),ylim=(0,8.25),xticks=[0,2,4,6,8],yticks=[0,2,4,6,8],
           xlabel="Analytic SE (× 100)",ylabel="Monte Carlo SE (× 100)")
    ax.text(.055,.88,"Absolute relative error",fontsize=7.7,transform=ax.transAxes,fontweight="bold")
    ax.text(.055,.78,f"Median {err.median():.2f}%   ·   Max. {err.max():.2f}%",fontsize=7.5,
            transform=ax.transAxes,color=SLATE)
    b.rect(0,228,PW,21,P["CERULEAN_LT"])
    b.text(PW/2,238.5,"Checks passed      M7   54/54       M9   473/473",8,BLUE,True,"center")
    b.foot(r"114.8 million grid points   ·   55-digit error $\leq 10^{-54}$",
           "59,520 tests of future-label leakage found no differences.")

    masks, submax, allmax = replay
    min_empty = min(map(min,masks))
    assert (round(submax,2),round(allmax,2),round(min_empty,2)) == (36.78,38.21,40.78)
    check = []
    m9._check_full_rejection(check)
    saved = checks9.loc[checks9.check=="full_support_rejection","setting"].item()
    assert check[0]["passed"] and check[0]["setting"] == saved
    value = float(saved.split("=")[-1])
    c.text(0,42,"62 empty sets in 1,650,000 E_eb_opt draws",8,INK,True)
    c.text(0,57,"10 distinct masks, ordered by minimum M",7.6)
    c.text(PW,57,"Sets",7.6,SLATE,True,"right")
    ax = c.ax(29,68,201,122)
    rows(ax,[str(i) for i in range(1,11)])
    ax.axvspan(29,40,facecolor=P["TEAL_LT"])
    ax.axvline(40,ls="--",color=SLATE,lw=1)
    for j,scores in enumerate(masks):
        ax.hlines(j,min(scores),max(scores),colors=RED,lw=1.15)
        unique,rep = np.unique(scores,return_counts=True)
        dots(ax,unique,[j]*len(unique),RED,11+4*rep)
        ax.text(1.135,j,str(len(scores)),color=SLATE,fontsize=7.6,
                transform=ax.get_yaxis_transform(),ha="right",va="center")
    ax.set(xlim=(29,121), xticks=[40,60,80,100,120], xlabel="Minimax e-value, M  (cutoff 40)")
    c.text(0,231,f"Minimum M for an empty set   {min_empty:.2f} > 40",8.1,RED,True)
    c.text(0,245,f"Max. nonempty M   {submax:.2f} in 29 affected settings, {allmax:.2f} in all 117",7.25)
    c.foot(f"Eight-field _invert() test     $E_+(U)$ = {value:.2f} > 40",
           "Full support rejected. Reused HT draws count by row.")

    cohort = table("9_width_power_comparison")
    opt = cohort[cohort.ci==OPT]
    assert len(opt)==117 and opt.empty_count.sum()==62
    assert cohort.groupby(keys).ci.nunique().eq(7).all()
    methods = ["M7", "Tight support", "E_grid", "E_cgf", "E_eb_ht", "E_eb_opt", "Wald"]
    d.text(0,44,"Method",7.5,SLATE,True)
    d.text(131,44,"Min. to max.  /  IQR  /  median",7.1,SLATE,False,"center")
    d.text(PW,44,"Min. coverage",7.5,SLATE,True,"right")
    ax = d.ax(56,56,154,165)
    rows(ax,methods)
    ax.axvline(0,color=SLATE,ls="--",lw=.8)
    ax.set(xlim=(-183,99),xticks=[-160,-80,0,80],xlabel="Width reduction (%)")
    for j, ci in enumerate(m9.METHODS):
        part = cohort[cohort.ci==ci]
        color = RED if ci=="Wald" else TEAL if ci==OPT else BLUE
        lo,q1,med,q3,hi = np.percentile(part.width_reduction_vs_m7_pct,[0,25,50,75,100])
        ax.hlines(j,lo,hi,lw=1.1,color=color)
        ax.hlines(j,q1,q3,lw=5.3,color=tint(color,.55))
        dots(ax,med,j,color,29,"D" if ci==OPT else "o")
        ax.text(1.34,j,f"{part.coverage.min()*100:.2f}%",ha="right",va="center",fontsize=7.7,
                transform=ax.get_yaxis_transform(),color=color,fontweight="bold")
    d.foot("E_eb_opt reduces width by 20.98% to 73.60%.",
           "Wald coverage fell to 87.79%, below the nominal 95%.")

    paired = opt[opt.method==GPPI].merge(opt[opt.method==HT],on=keys[:-1],
                                         suffixes=("","_ht"),validate="one_to_one")
    np.testing.assert_allclose(paired.width/paired.width_ht, paired.gppi_over_ht_width)
    assert len(paired)==57 and len(opt[opt.method==HT])==60
    paired["diff"] = 100*(paired.gppi_over_ht_width-1)
    narrower = []
    for j,(models,labels,lim,ticks) in enumerate([
            (["actual_T","Lung"],["actual_T","Lung"],(-40.8,1.5),[-40,-30,-20,-10,0]),
            (["vm_CD3","projected_T"],["vm_CD3","projected_T"],(-.48,.67),[-.4,-.2,0,.2,.4,.6])]):
        y = 41+107*j
        e.text(0,y,"Narrower pairs" if j==0 else "Near parity",7.8,INK,True)
        e.text(PW,y,"Range of width change (%)",7.3,SLATE,False,"right")
        ax = e.ax(66,y+12,130,65)
        rows(ax,["",""],space=.63)
        ax.set(xlim=lim,xticks=ticks)
        ax.axvline(0,ls="--",lw=.9,c=SLATE)
        for i,(model,label) in enumerate(zip(models,labels)):
            vals = paired.loc[(paired.dataset==LUNG if model=="Lung" else paired.model==model),"diff"]
            n = (vals<0).sum()
            narrower.append(n)
            color = [JADE,TEAL,RED,GOLD][2*j+i]
            ax.hlines(i,vals.min(),vals.max(),color=LIGHT,lw=1)
            jitter = np.linspace(-.27,.27,len(vals))[np.argsort(np.arange(len(vals))*0.618034 % 1)]
            dots(ax,vals,i+jitter,color,20,alpha=.9)
            for dy,txt,sty in [(-.16,label,True),(.17,f"{n}/{len(vals)}",False)]:
                ax.text(-.50,i+dy,txt,ha="left",va="center",fontsize=7.5,
                        transform=ax.get_yaxis_transform(),color=INK if sty else SLATE,
                        fontweight="bold" if sty else "normal")
            ax.text(1.50,i,f"{signed(vals.min())} to {signed(vals.max())}",ha="right",va="center",
                    transform=ax.get_yaxis_transform(),fontsize=7.1,color=SLATE)
    assert narrower==[18,12,7,0]
    e.foot("57 GPPI–HT pairs plus 3 HT-only settings", "Counts show narrower GPPI intervals. The two scales differ.")

    single = table("9_single_unit_comparison")
    u = single[single.ci==OPT]
    assert len(u)==1710 and u.unit_id.nunique()==73 and u.coverage.min()>=.997
    f.key(3,42,"M7",MIST,"s")
    f.key(61,42,"E_eb_opt",TEAL)
    f.text(PW,42,"Median change",7.3,SLATE,True,"right")
    ax = f.ax(61,54,154,149)
    labels = []
    for j, dataset in enumerate([ALL,LUNG]):
        for i, frac in enumerate(BUDGETS):
            group = single[(single.dataset==dataset) & (single.f==frac)]
            m = group[group.ci=="E_m7"].width.median()
            sub = group[group.ci==OPT]
            v = sub.width.median()
            change = sub.width_reduction_vs_m7_pct.median()
            labels.append(("T/B" if j==0 else "Lung")+f"   {frac:.0%}")
            k = j*3+i
            ax.hlines(k,v,m,color=LIGHT,lw=2.2)
            dots(ax,m,k,MIST,29,"s")
            dots(ax,v,k,TEAL,31)
            ax.text(1.29,k,f"−{change:.1f}%",transform=ax.get_yaxis_transform(),
                    ha="right",va="center",fontsize=7.7,color=TEAL,fontweight="bold")
    rows(ax,labels)
    ax.set(xlim=(.4,1.46),xticks=[.5,.75,1,1.25],xlabel="Median 95% CI width")
    ax.axhline(2.5,c=LIGHT,lw=.7)
    sub = u[(u.f==.2) & (u.method==GPPI) & (u.theta_true<0)]
    detect = 100*sub.groupby("dataset").event2_prob.mean()
    f.text(0,242,"53 patients and 20 lung cores   ·   Median change −51.0%",7.9,INK,True)
    assert round(u.width_reduction_vs_m7_pct.median(),1)==51.0
    f.foot(f"Segregation detection   T/B {detect[ALL]:.3f}%   ·   Lung {detect[LUNG]:.2f}%",
           "GPPI at 20% with true D < 0. Overall OPT coverage ≥ 99.70%.")
    return fig


def bio_figure():
    fig, (a,b,c,d,e,f) = plate(3, [
        ("Anatomical contrasts and recovery of the CRC comparison", "M8"),
        ("Lung tissue cores, regional enrichment and quadrant errors", "M8")], [
        ("Haist anatomical contrasts", "Measured difference (percentage points) and 95% bootstrap CI"),
        ("Schürch front minus Orion bulk", "25 versus 21 patients   ·   Signed differences in percentage points"),
        ("HistoPlexer on CRC, 8–20 µm", "E_eb_opt on identical masks   ·   10,000 draws per setting"),
        ("Lung histology, 0–20 µm", "Measured D in 10 LUSC and 10 LUAD cores"),
        ("Orion regional enrichment", "1,164 tiles   ·   23 patients   ·   83 components   ·   1,541 edges"),
        ("Spatial correlation of errors", "Adjacent quadrants within registered windows")])
    contrasts, recovery, regions, verification = [table("8_"+s) for s in
        ("biological_contrasts","contrast_recovery","multimodel_regions","verification_checks")]
    assert len(verification)==207 and verification.passed.all()
    lung, crc = "LUSC_vs_LUAD", "Schurch_front_vs_Orion_bulk"
    pairs = [("PT_vs_LN_benign","PT vs benign LN"),
             ("LN_met_vs_LN_benign","Metastatic vs benign LN"),
             ("PT+LN_met_vs_LN_benign+LN_met_adjacent","Tumor vs tumor-free")]
    endpoints = ["D  8–20", "D  0–20", "mSIGHT"]
    contrasts["endpoint"] = np.where(contrasts.graph==ANN,0,np.where(contrasts.estimand=="D",1,2))
    haist = contrasts[contrasts.contrast.isin([p[0] for p in pairs])]
    groupkeys = ["contrast","design","endpoint"]
    assert haist.groupby(groupkeys).delta_true.nunique().eq(1).all()
    hc = haist.drop_duplicates(groupkeys).set_index(groupkeys)
    a.key(0,42,"Cohort",BLUE)
    a.key(76,42,"Within patient",TEAL,"D")
    a.text(PW,42,"mSIGHT at 0–20 µm",7.2,SLATE,False,"right")
    ax = a.ax(65,52,193,171)
    ax.set(xlim=(-5.45,8.4),ylim=(11.55,-.55),xticks=[-4,-2,0,2,4,6,8],
           xlabel="Difference (percentage points)")
    ax.axvline(0,color=SLATE,ls=(0,(3,2)),lw=.85)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for k,(contrast,label) in enumerate(pairs):
        n = int(hc.loc[(contrast,"paired",0),"n_shared"])
        ax.axhspan(4*k-.45,4*k+.45,xmin=-.335, xmax=1, clip_on=False, color=P["BG_TINT"],lw=0,zorder=2)
        ax.text(-.335,4*k,label,fontsize=7.7,fontweight="bold",va="center",
                transform=ax.get_yaxis_transform())
        ax.text(.96,4*k,f"{n} pairs",fontsize=7.5,fontweight="bold",color=TEAL,
                va="center",ha="right",transform=ax.get_yaxis_transform())
        for h,endpoint in enumerate(endpoints):
            y = 4*k+1+h
            ax.text(-.045,y,endpoint,transform=ax.get_yaxis_transform(),va="center",ha="right",
                    color=SLATE,fontsize=7.4)
            for design,dy,col,marker in [("cohort",-.165,BLUE,"o"),("paired",.165,TEAL,"D")]:
                v = hc.loc[(contrast,design,h)]
                ax.hlines(y+dy,100*v.true_lo,100*v.true_hi,color=col,lw=1.05)
                dots(ax,100*v.delta_true,y+dy,col,17,marker)
    pmin = haist[haist.design=="paired"].p_true_holm.min()
    a.foot(f"Paired Holm P ≥ {pmin:.3f} across endpoints (rounded)",
           "The cohort arms overlap. Only shared patients enter paired tests.")

    crc_data = contrasts[(contrasts.contrast==crc) & (contrasts.model!="morph_center")]
    assert len(crc_data)==27 and not crc_data.significant_opposite.any()
    models = [("vm_CD3","VirTues-M2"),("projected_T","HistoPlexer"),("actual_T","Meas. CD3")]
    rules = [("top_k","top-k"),("youden_z","youden_z"),("half_count","half_count")]
    wide = crc_data.pivot(index=["model","rule"],columns="endpoint",values="delta_pred")
    obs = crc_data.groupby("endpoint").delta_true.first()
    b.text(0,44,"Model",7.4,SLATE,True)
    b.text(64,44,"Rule",7.4,SLATE,True)
    for i, name in enumerate(endpoints):
        b.text(138+49*i,44,name,7.3,SLATE,True,"center")
    b.text(0,62,"Measured reference",7.7,INK,True)
    for k in range(3):
        b.rect(114+49*k,54,47,16,INDIGO)
        b.text(138+49*k,62,signed(100*obs[k]),7.7,"white",True,"center")
    for i,(model,name) in enumerate(models):
        y = 84+53*i
        b.text(0,y+15,name,7.6,INK,True)
        for j,(rule,desc) in enumerate(rules):
            yy = y+15*j
            b.text(64,yy,desc,7.3)
            for k,x in wide.loc[(model,rule)].items():
                col = RED if x<0 else BLUE
                b.rect(114+49*k,yy-6.9,47,13.8,tint(col,.12+min(.47,abs(x)*4)))
                b.text(138+49*k,yy,signed(100*x),7.55,INK,True,"center")
    b.key(1,242,"Negative",RED,"s")
    b.key(74,242,"Positive",BLUE,"s")
    b.text(PW,242,"Top-k uses true counts.",7.3,SLATE,False,"right")
    b.foot("OOF youden_z fits thresholds on other patients.",
           "Site, cohort and assay vary together. No significant reversal.")

    matched = verification[verification.check.str.startswith("CRC_HT_E_eb_opt_")]
    gppi = recovery[(recovery.contrast==crc) & (recovery.model=="projected_T") &
                    (recovery.graph==ANN) & (recovery.estimand=="D")]
    both = matched.merge(gppi,on=["rule","f"],validate="one_to_one").set_index(["rule","f"])
    assert len(both)==4 and (both.ht_eb_opt_width<both.eb_opt_width).all()
    for x, title in [(1,"Budget"),(46,"Arm"),(117,"Bias (%)"),(167,"Sign (%)"),(231,"CI width")]:
        c.text(x,43,title,7.6,SLATE,True,"left" if x<90 else "center")
    for i,(rule,tag) in enumerate([("youden_z","Patient-OOF youden_z"),("top_k","Oracle top-k")]):
        y0 = 62+99*i
        c.rect(0,y0-8,PW,15,P["BG_TINT"])
        c.text(5,y0,tag,7.9,INK,True)
        for j,budget in enumerate([.2,.3]):
            y = y0+20+37*j
            v = both.loc[(rule,budget)]
            c.text(3,y+7.8,f"{budget:.0%}",8,INK,True)
            for h,(prefix,method,col) in enumerate([("ht_","HT",BLUE),("","GPPI",TEAL)]):
                yy = y+15.5*h
                c.text(46,yy,method,7.6,col,True)
                for xx,metric in [(117,"bias_detection"),(167,"sign_recovery")]:
                    val = v[prefix+"eb_opt_"+metric]
                    c.rect(xx-21,yy-6.2,42,12.4,P["BG_TINT"])
                    c.rect(xx-21,yy-6.2,42*val,12.4,tint(col,.23))
                    c.text(xx,yy,pct1(val),7.7,INK,False,"center")
                c.text(231,yy,f"{v[prefix+'eb_opt_width']:.6f}",7.6,col,True,"center")
    c.foot("Pure HT gives slightly narrower intervals in all four pairs.",
           "Sign recovery requires the CI to exclude zero on the true side.")

    tissue = table("6_niche_fields")
    means = tissue[tissue.graph=="0-20um"].groupby(["site","core"]).D_true.mean()
    contrast = contrasts[contrasts.contrast==lung].iloc[0]
    assert len(means)==20 and contrast.n_A==contrast.n_B==10
    assert np.isclose(means["LUSC"].mean()-means["LUAD"].mean(),contrast.delta_true)
    ax = d.ax(48,39,202,47)
    rows(ax, ["LUSC","LUAD"])
    for j,site in enumerate(("LUSC","LUAD")):
        vals = np.sort(means[site].values)*100
        y = j+np.tile([-.12,.12],5)
        dots(ax, vals,y,[INDIGO,TEAL][j],22,alpha=.83)
        ax.plot(vals.mean(),j,"|",c=INK,mew=1.6,ms=13,zorder=5)
    ax.set(xlim=(-32.5,0),xticks=[-30,-20,-10,0],xlabel="Core mean D (percentage points)")
    d.text(0,127,f"LUSC − LUAD   {signed(100*contrast.delta_true)} pp    ·    Exact P = {contrast.p_true:.3f}",8.2,INK,True)
    d.text(0,142,"E_eb_opt sign recovery with simulated label errors",7.7,SLATE,True)
    lung_data = recovery[recovery.contrast==lung]
    ax = tracks(d.ax(38,156,133,67))
    for j,(model,rule) in enumerate([("sim_90","iid"),("sim_90","spatial_corr"),
                                    ("sim_95","iid"),("sim_95","spatial_corr")]):
        u = lung_data[(lung_data.model==model)&(lung_data.rule==rule)].sort_values("f")
        color = BLUE if j<2 else TEAL
        marker = "o" if j%2==0 else "D"
        ax.plot(100*u.f,100*u.eb_opt_sign_recovery,marker=marker,c=color,lw=1.2,
                ls="-" if j%2==0 else "--",ms=4.3,mfc="white" if j%2 else color)
        d.key(183,165+j*15.3,f"{model[-2:]}%  {rule.split('_')[0]}",color,marker,7.3)
    ax.set(xlim=(8.5,31.5),xticks=[10,20,30],ylim=(0,8.6),yticks=[0,2,4,6,8],
           xlabel="Cell budget (%)",ylabel="Sign recovery (%)")
    d.foot("The histology contrast is descriptive.",
           "Ticks mark means. Each condition uses 30 simulated predictors.")

    spatial = regions[regions.section=="spatial_validation"]
    geom = regions[(regions.section=="geometry") & (regions.study=="Orion")].iloc[0]
    assert geom.n_eligible_components==83 and geom.eligible_windows==1164
    assert spatial.n_pt.eq(23).all() and spatial.n_edges.eq(1541).all()
    assert spatial.n_certified_patients.eq(0).all() and spatial.eb_opt_sign_recovery.max()<=.0179
    assays = [("VirTues-M2","CD3_vs_CD20"),("HistoPlexer","CD3_vs_CD20"),
              ("HIPI","CD3_vs_CD20"),("VirTues-M2","CK_vs_CD3")]
    names = ["VirTues-M2","HistoPlexer","HIPI","KRT8 / CD3"]
    assay_cols = [BLUE,TEAL,INDIGO,GOLD]
    e.text(0,41,"Tile error (%)",7.8,INK,True)
    e.text(PW,41,"Components certified retrospectively",7.5,SLATE,True,"right")
    ax = e.ax(56,52,126,73)
    rows(ax,names)
    ax.set(xlim=(0,65),xticks=[0,20,40,60])
    e.text(0,157,"E_eb_opt sign recovery (%)",7.8,INK,True)
    for k, frac in enumerate(BUDGETS):
        e.text(113+k*58,173,f"{frac:.0%}",7.5,SLATE,True,"center")
    e.text(0,173,"Tile budget",7.5,SLATE,True)
    for j,(model,axis) in enumerate(assays):
        z = spatial[(spatial.model==model)&(spatial.marker_axis==axis)].sort_values("f")
        assert len(z)==3 and z.n_certified_components.eq(7 if j==3 else 0).all()
        err = 100*z.error_rate.iloc[0]
        ax.barh(j,err,height=.48,color=assay_cols[j])
        ax.text(err+1.6,j,f"{err:.1f}",fontsize=7.3,va="center",color=SLATE)
        ax.text(1.50,j,f"{int(z.n_certified_components.iloc[0])}/83",fontsize=7.7,va="center",
                ha="right",color=INK,fontweight="bold",transform=ax.get_yaxis_transform())
        e.text(0,189+15.5*j,names[j],7.5)
        for k,val in enumerate(z.eb_opt_sign_recovery*100):
            e.rect(85+k*58,182.3+15.5*j,56,13.5,tint(assay_cols[j],.1+val*.22))
            e.text(113+k*58,189+15.5*j,f"{val:.2f}",7.5,INK,True,"center")
    e.foot("Stage 1 certified 0/23 patients. Sign recovery ≤ 1.79%.",
           "CD3/CD20 in rows 1–3. Row 4 uses KRT8 (P05787) vs Pan-CK.")

    quad = regions[regions.section=="quadrant_concordance"].set_index(["study","model","marker_axis"])
    for i,txt in enumerate(["VirTues-M2","HistoPlexer","HIPI","CK / CD3"]):
        f.key([0,78,155,195][i],42,txt,assay_cols[i],"s",7.2)
    ax = tracks(f.ax(65,56,190,167),"x")
    ax.set(ylim=(-.61,2.61),xlim=(0,.61),xticks=[0,.1,.2,.3,.4,.5,.6],
           xlabel="Error autocorrelation")
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    for j,study in enumerate(COHORTS):
        info = quad.loc[(study,*assays[0])]
        for yy,label,style in [(j-.17,study.replace("Schurch","Schürch"),True),
                                (j+.04,f"{int(info.n_pt)} patients",False),
                                (j+.25,f"{int(info.n_quadrants):,} quadrants",False)]:
            ax.text(-.33,yy,label,fontsize=7.4,va="center",transform=ax.get_yaxis_transform(),
                    color=INK if style else SLATE,fontweight="bold" if style else "normal")
        for k,assay in enumerate(assays):
            value = quad.loc[(study,*assay),"error_autocorr"]
            y = j+(k-1.5)*.203
            ax.barh(y,value,height=.134,color=assay_cols[k])
            ax.text(value+.012,y,f"{value:.3f}",fontsize=7.25,va="center",color=SLATE)
    f.foot("Quadrants and full tiles use different samples.",
           "CD3/CD20 for all models. Only VirTues-M2 also has CK/CD3.")
    return fig


def accuracy_curves(panel, data, metrics, limits, captions):
    """Two vertically aligned comparisons at the four simulated accuracies."""
    panel.key(0,42,"Independent errors",BLUE)
    panel.key(127,42,"Spatially correlated errors",TEAL,"D")
    for i,(metric,subset) in enumerate(metrics):
        y = 61+96*i
        panel.text(0,y,captions[i],7.7,INK,True)
        ax = tracks(panel.ax(32,y+12,182,56))
        for j, rule in enumerate(["iid","spatial_corr"]):
            v = data[(data.rule==rule)&(data.budget_mode==subset)].sort_values("model")
            xs = v.model.str[-2:].astype(int).to_numpy()
            assert xs.tolist()==[85,90,95,98]
            values = v[metric].to_numpy()
            col = [BLUE,TEAL][j]
            ax.plot(xs,values,color=col,lw=1.3,ls="--" if j else "-")
            dots(ax,xs,values,col,22,"D" if j else "o")
            top = values[-1] == data[data.budget_mode==subset].groupby("model")[metric].max().loc["sim_98"]
            suffix = " pp" if metric=="C_power_gain_pp" else "%"
            prefix = "+" if metric=="C_power_gain_pp" else ""
            panel.text(PW,y+(22 if top else 38),f"{prefix}{values[-1]:.2f}"+suffix,7.6,col,True,"right")
        ticks = limits[i]
        ax.set(xlim=(84.5,98.5),xticks=[85,90,95,98],yticks=ticks,
               ylim=(-ticks[-1]*.06,ticks[-1]*1.16))
        if i==1:
            ax.set_xlabel("Simulated accuracy (%)")


def joint_figure():
    fig, (a,b,c,d,e,f) = plate(4, [
        ("Joint calibration    Error control, interval width and verification cost", "M10"),
        ("Budget reallocation, early stopping and family-wise error", "M10")], [
        ("Route A joint error", "False cohort stop or fallback miss   ·   Nominal cap 5%"),
        ("Price of splitting α", "Route A versus Stage 2 alone   ·   20% expected cell budget"),
        ("Route B verification savings", "112 patients   ·   0–20 µm   ·   20% budget with equal split"),
        ("Route C budget reallocation", "Fixed 20% budget   ·   112 patients, 0–20 µm, equal split"),
        ("Route A early stops in lung", "20 cores   ·   Stops without verification in 30 predictor draws"),
        ("Marginal error and family-wise risk", "Routes B and C   ·   95% iid accuracy, 8–20 µm, 112 patients")])
    checks, joint, cost = [table("10_"+name) for name in ("exact_checks","joint_summary","budget_savings")]
    assert len(checks)==243 and checks.passed.all() and len(joint)==len(cost)==11340
    route_a = joint[joint.route=="A"]
    assert route_a.loc[~route_a.oracle,"stage1_stop"].eq(0).all()
    splits = [.01,.025]
    exact = checks[checks.check=="A_exact_joint_miss"]
    mc = checks[checks.check=="A_joint_MC_error"]
    assert len(exact)==6 and len(mc)==4
    a.key(0,42,"(0.01, 0.04)",BLUE)
    a.key(96,42,"(0.025, 0.025)",TEAL,"D")
    a.text(PW,42,"Maximum",7.5,SLATE,True,"right")
    ax = a.ax(63,61,149,157)
    rows(ax,["Standard","Unequal","Boundary","Held-out fold","Pooled OOF"])
    ax.set(xlim=(-.15,5.15),xticks=range(6),xlabel="Joint error (%)")
    ax.axvline(5,ls="--",color=RED,lw=1.1)
    ax.axhline(2.5,lw=.75,color=LIGHT)
    a.text(0,60,"Exact",7.3,INK,True)
    a.text(0,157,"Simulation",7.3,INK,True)
    for i,label in enumerate(["standard","unequal","boundary","heldout_fold","pooled_oof"]):
        pair = []
        for j,alpha in enumerate(splits):
            if i<3:
                val = exact.loc[(exact.design==label)&(exact.alpha1==alpha),"value"].item()
            else:
                val = mc.loc[(mc.scope==label)&np.isclose(mc.alpha2,.05-alpha),"value"].item()
                chk = route_a[(route_a.scope==label)&(route_a.alpha1==alpha)]
                assert np.isclose(val,chk.max_joint_error.max())
            yy = i+(j-.5)*.33
            ax.hlines(yy,0,100*val,color=LIGHT,lw=1.1)
            dots(ax,100*val,yy,[BLUE,TEAL][j],27,["o","D"][j])
            pair.append(100*val)
        ax.text(1.33,i,f"{max(pair):.{3 if i<3 else 2}f}%",ha="right",va="center",
                transform=ax.get_yaxis_transform(),fontsize=7.8,fontweight="bold",color=INK)
    a.foot("All 243 M10 checks passed.",
           "OOF reuses patients. The held-out fold models deployment.")

    pooled = cost[(cost.scope=="pooled_oof") & (cost.f==.2)]
    price = pooled[(pooled.route=="A") & (pooled.budget_mode==TOTAL) &
                   (~pooled.model.str.startswith("sim") | (pooled.dataset==LUNG))]
    np.testing.assert_allclose(100*(price.s2_width/price.width_at_05_same_set-1),price.price_pct,atol=1e-10)
    assert price.groupby(["dataset","alpha1"]).size().tolist()==[10,10,6,6,10,10]
    means = price.groupby(["dataset","alpha1"]).price_pct.mean()
    b.text(0,42,r"$(\alpha_1,\alpha_2)$",7.7,INK,True)
    b.text(78,42,"Matched masks and populations",7.6,SLATE)
    for j,(name,col) in enumerate([("All 112",BLUE),("Orion 21",INDIGO),("Lung 20",TEAL)]):
        b.key([1,82,175][j],60,name,col,"s")
    ax = tracks(b.ax(65,73,191,147),"x")
    ax.set(xlim=(0,16.8),xticks=[0,4,8,12,16],ylim=(2.52,-.52),xlabel="Mean increase in CI width (%)")
    ax.set_yticks(range(3),["(0, 0.05)","(0.01, 0.04)","(0.025, 0.025)"])
    ax.tick_params(axis="y",length=0,pad=6)
    for i,alpha in enumerate([0.,*splits]):
        for j,(dataset,col) in enumerate([(ALL,BLUE),(ORION,INDIGO),(LUNG,TEAL)]):
            v = means.loc[dataset,alpha] if alpha else 0.
            yy=i+(j-1)*.256
            ax.barh(yy,v,height=.175,color=col)
            if i==0:
                ax.plot(0,yy,marker="|",ms=6,color=col,mew=1.9,clip_on=False)
            ax.text(v+.36,yy,f"+{v:.2f}%" if v else "0%",fontsize=7.45,va="center",color=col,fontweight="bold")
    b.foot("Pooled OOF with a patient-level total-error budget",
           "10 real settings per T/B cohort and 6 lung simulations per split.")

    same = pooled[(pooled.dataset==ALL) & (pooled.graph==CLIN) & (pooled.alpha1==.025) &
                  pooled.model.str.startswith("sim")]
    bcost = same[same.route=="B"]
    assert cost[(cost.route=="B") & ~cost.oracle & ~cost.model.str.startswith("sim")].saved_pct.eq(0).all()
    accuracy_curves(c,bcost,[("saved_pct",ORACLE),("saved_pct",TOTAL)],
                    [[0,20,40,60],[0,.1,.2,.3]],
                    ["Oracle counts   ·   Expected cells saved (%)",
                     "Conformal   ·   Expected cells saved (%)"])
    c.foot("Oracle 0.73–51.23%   ·   Conformal 0.00–0.31%",
           "Real virtual stains saved 0% of cells under conformal calibration.")

    ccost = same[same.route=="C"]
    assert (ccost.f_net<=.2+1e-12).all()
    accuracy_curves(d,ccost,[("C_tightening_pct",ORACLE),("C_power_gain_pp",ORACLE)],
                    [[0,20,40,60],[0,5,10,15]],
                    ["Oracle counts   ·   Width reduction versus B (%)",
                     "Oracle counts   ·   Sign-detection gain versus B (pp)"])
    gain = ccost[(ccost.budget_mode==ORACLE) & (ccost.model=="sim_98")].set_index("rule")
    delta = gain.loc[["iid","spatial_corr"],"C_tightening_pct"].to_numpy()
    d.foot(f"At 98% accuracy   ·   iid −{delta[0]:.2f}%   ·   spatial −{delta[1]:.2f}%",
           "Route C reallocates cells to units still awaiting verification.")

    lung = pooled[(pooled.dataset==LUNG)&(pooled.route=="A")&(pooled.alpha1==.025)]
    assert lung.n_predictors.eq(30).all()
    e.text(0,43,"Pooled OOF, 0–20 µm   ·   Equal α split",7.8,INK,True)
    for j,label in enumerate(["90%","95%","98%"]):
        e.text(117+57*j,68,label,7.8,SLATE,True,"center")
    e.text(0,68,"Accuracy",7.6,SLATE,True)
    for k,(mode,desc) in enumerate([(TOTAL,"Conformal, total-error budget"),(ORACLE,"Oracle FP/FN counts")]):
        y = 90+81*k
        e.text(0,y,desc,8,INK,True)
        for i,rule in enumerate(["iid","spatial_corr"]):
            yy = y+22+25*i
            e.text(2,yy,"Independent" if i==0 else "Spatial",7.7)
            for j,acc in enumerate([90,95,98]):
                hit = lung[(lung.model==f"sim_{acc}") & (lung.rule==rule) & (lung.budget_mode==mode)]
                count = 30-int(hit.n_with_s2.item())
                assert np.isclose(hit.stage1_stop.item(),count/30)
                x = 117+j*57
                e.rect(x-27,yy-11,54,22,tint(TEAL,.065+.935*count/30))
                e.text(x,yy,f"{count}/30",8.1,"white" if count==30 else INK,True,"center")
    e.text(0,244,"Oracle counts require the true classification errors.",7.6)
    e.foot("At 95% and 98%, every oracle draw stopped early.",
           "No conformal Route A setting had a finite calibration rank.")
    assert route_a.loc[~route_a.oracle,"finite_rank_fraction"].eq(0).all()

    bad = joint[(joint.dataset==ALL)&(joint.scope=="pooled_oof")&(joint.f==.2)&
                (joint.graph==ANN)&(joint.model=="sim_95")&(joint.rule=="iid")&
                (joint.budget_mode==TOTAL)&(joint.alpha1==.025)&(joint.route.isin(["B","C"]))]
    assert set(bad.route)=={"B","C"} and bad.s2_wrong_sign.eq(0).all()
    assert bad.guarantee.eq("marginal_unit").all()
    u = bad.iloc[0]
    draws = int(u.n_predictors)
    n,locked = int(u.n_units)*draws,round(u.n_locked*draws)
    wrong,any_wrong = round(u.stage1_false_sign*n),round(u.any_wrong_decision*draws)
    assert (n,locked,wrong,any_wrong)==(3360,119,12,11)
    ratios = np.array([wrong/n,wrong/locked,any_wrong/draws])
    np.testing.assert_allclose(bad[["stage1_false_sign","false_sign_among_locks","any_wrong_decision"]],
                               np.tile(ratios,(2,1)),atol=1e-12)
    f.text(0,42,"Pooled total error   ·   20% budget, equal α split",7.8,INK,True)
    labels = ["False signs per patient–draw pair", "False signs among certificates", "Draws with ≥1 false decision"]
    for j,(name,frac,label) in enumerate(zip(labels,ratios,["12/3,360","12/119","11/30"])):
        y = 70+j*57
        col = (BLUE,INDIGO,RED)[j]
        f.text(0,y,name,8.1,INK,True)
        f.text(PW,y,f"{label}     {frac:.{3 if j==0 else 2}%}",8.2,col,True,"right")
        f.rect(0,y+11,PW,12,P["BG_TINT"])
        f.rect(0,y+11,PW*frac/.4,12,col)
    for val in (0,10,20,30,40):
        f.text(val/40*PW,218,f"{val}%",7.2,SLATE,False,"center" if 0<val<40 else
               ("left" if val==0 else "right"))
    f.rect(PW/8-.45,192,.9,18,SLATE)
    f.text(0,241,"The tick marks the 5% family-wise target. No Stage 2 sign errors.",7.3)
    f.foot("11 of 30 draws had a false decision (36.67%).",
           "Marginal calibration does not control family-wise error at 5%.",RED)
    return fig


def main():
    configure()
    export(exact_figure(newman_error()),1)
    replay = replay_empty_sets(table("9_width_power_comparison").query("ci == @OPT"))
    export(theory_figure(replay),2)
    export(bio_figure(),3)
    export(joint_figure(),4)


if __name__ == "__main__":
    main()


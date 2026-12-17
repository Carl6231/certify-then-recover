"""Shared Nature Methods editorial visual system for Round 39 flagship Main Figures (a-o).

Provides:
  1. "Mineral Daylight" luminous colorblind-safe editorial palette & custom colormaps.
  2. Crisp paper-white matplotlib rcParams (`set_editorial_style`), panel tags, scale bars,
     and 300-dpi PNG + lossless PDF exporters writing to `results/main_figures/`.
  3. Authentic real spatial tissue / multiplex fluorescence / VirTues-M2 / triad / Lung WKB
     loaders strictly verified against Round 37/38/39 datasets (zero synthetic mock tissue).
  4. Exact Orion MILP opposite-sign witness solver (`compute_orion_witnesses`).
  5. Programmatic screen-pixel text-overlap auditor (`audit_text_overlaps`) and
     4-quadrant high-resolution QA slicer (`export_quadrants`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Polygon as MplPolygon, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde
from shapely import wkb
from shapely.affinity import scale as shp_scale
from shapely.geometry import Point
from shapely.prepared import prep

from certify_then_recover import identification as ident
from certify_then_recover.stats_utils import BENCHMARK_ROOT, RESULTS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

R37_DATA = BENCHMARK_ROOT / "round37_marker_localization_20261213" / "data"
R38_DATA = BENCHMARK_ROOT / "round38_spatial_errors_20261215" / "data"
NICHE_DATA = R38_DATA / "niche"
MAIN_FIG_DIR = RESULTS / "main_figures"

DEFAULT_LUNG_CORE = "47a97c4b00cf"  # LUAD: 15,114 C, 2,052 T, 73 B, 15/15 fields seg., mean D=-0.2591

# ---------------------------------------------------------------------------
# 1. "Luminous Mineral Atelier" (v2) Editorial Palette & Custom Colormaps
# ---------------------------------------------------------------------------

PAL: dict[str, str] = {
    "INK": "#141E2B",
    "SLATE": "#475569",
    "MUTED": "#7D8FA3",
    "HAIRLINE": "#D8E2EC",
    "GRID": "#E8EEF4",
    "BG_TINT": "#F6F8FB",
    # Focal Hero Pair: Deep Cerulean + Lagoon Teal
    "SAPPHIRE": "#1B6CA8",
    "SAPPHIRE_MID": "#5AA3D8",
    "SAPPHIRE_LT": "#E6F2FB",
    "CERULEAN": "#1B6CA8",
    "CERULEAN_MID": "#5AA3D8",
    "CERULEAN_LT": "#E6F2FB",
    "TEAL": "#0F8B8D",
    "TEAL_MID": "#59C3C3",
    "TEAL_LT": "#E3F5F5",
    # Alert / Distortion: Refined Coral-Crimson
    "VERMILION": "#D94F4E",
    "VERMILION_MID": "#EC8A85",
    "VERMILION_LT": "#FDECEA",
    "CORAL": "#D94F4E",
    "CORAL_MID": "#EC8A85",
    "CORAL_LT": "#FDECEA",
    # Secondary Contrast: Warm Marigold
    "AMBER": "#E49B2A",
    "AMBER_MID": "#F2C56D",
    "AMBER_LT": "#FEF5E4",
    "MARIGOLD": "#E49B2A",
    "MARIGOLD_MID": "#F2C56D",
    "MARIGOLD_LT": "#FEF5E4",
    # Measured Reference: Fresh Jade
    "EMERALD": "#24966A",
    "EMERALD_MID": "#6EC7A1",
    "EMERALD_LT": "#E5F6EE",
    "JADE": "#24966A",
    "JADE_MID": "#6EC7A1",
    "JADE_LT": "#E5F6EE",
    # Supporting editorial tones
    "INDIGO": "#5B6EA6",
    "INDIGO_LT": "#E8ECF6",
    "ROSE": "#C96A7A",
    "ROSE_LT": "#F8E5E9",
    # Calm Airy Neutrals (baselines/controls so hero signals pop)
    "MIST": "#7D8FA3",
    "MIST_LT": "#CBD5E1",
    "SAND": "#B0A395",
    "SAND_LT": "#E7E2DC",
    "TAUPE": "#B0A395",
    "TAUPE_LT": "#E7E2DC",
}

COHORT_PAL: dict[str, str] = {
    "Orion": PAL["CERULEAN"],
    "Schurch": PAL["MARIGOLD"],
    "Haist": PAL["INDIGO"],
    "Lung": PAL["TEAL"],
}

MODEL_PAL: dict[str, str] = {
    "vm_CD3": PAL["CORAL"],
    "projected_T": PAL["MARIGOLD"],
    "actual_T": PAL["JADE"],
    "y_true": PAL["CERULEAN"],
    "vm_CD45": PAL["INDIGO"],
    "morph_center": PAL["TAUPE"],
    "stain": PAL["ROSE"],
}

CMAP_VM = LinearSegmentedColormap.from_list(
    "mineral_vm_v2",
    [(0.00, "#FAFBFD"), (0.35, "#74CACB"), (0.70, "#1B6CA8"), (1.00, "#D94F4E")],
    N=256,
)

CMAP_SHIFT = LinearSegmentedColormap.from_list(
    "mineral_shift_v2",
    [(0.00, "#FCFBF8"), (0.38, "#F2C56D"), (0.74, "#D94F4E"), (1.00, "#8E1E26")],
    N=256,
)

CMAP_COV = LinearSegmentedColormap.from_list(
    "mineral_cov_v2",
    [(0.00, "#D94F4E"), (0.50, "#F6F8FB"), (1.00, "#0F8B8D")],
    N=256,
)

CMAP_SEQ_TEAL = LinearSegmentedColormap.from_list(
    "mineral_seq_teal_v2",
    [(0.00, "#F4FAFA"), (0.45, "#7CCEC8"), (0.80, "#1B7F86"), (1.00, "#0E4F5E")],
    N=256,
)


def cov_norm(vmin: float = 0.65, vcenter: float = 0.90, vmax: float = 1.00) -> TwoSlopeNorm:
    """Two-slope diverging normalization centered at nominal coverage (default 0.90)."""
    return TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)


# ---------------------------------------------------------------------------
# 2. Publication rcParams, Panel Tags, Scale Bars & Exporters
# ---------------------------------------------------------------------------

def set_editorial_style() -> None:
    """Apply crisp Nature Methods 'Luminous Mineral Atelier' paper-white typography & hairlines."""
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "none",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": PAL["INK"],
        "axes.titlepad": 5.0,
        "axes.labelsize": 7.8,
        "axes.labelcolor": PAL["INK"],
        "axes.labelpad": 3.0,
        "axes.edgecolor": PAL["SLATE"],
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": PAL["GRID"],
        "grid.linewidth": 0.55,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "xtick.color": PAL["SLATE"],
        "ytick.color": PAL["SLATE"],
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "text.color": PAL["INK"],
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "legend.handlelength": 1.25,
        "legend.handletextpad": 0.42,
        "legend.borderpad": 0.28,
        "legend.labelspacing": 0.28,
        "lines.linewidth": 1.55,
        "patch.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })


def add_chapter_banner(
    fig: plt.Figure,
    y_fig: float,
    x0: float,
    x1: float,
    number: str,
    title: str,
    color: str = PAL["CERULEAN"],
    *,
    fontsize: float = 8.1,
) -> None:
    """Draw a sleek Nature-style chapter divider: compact numbered badge + title + crisp hairline."""
    pill_w = 0.022
    pill_h = 0.0145
    pill = FancyBboxPatch(
        (x0, y_fig - pill_h * 0.5),
        pill_w,
        pill_h,
        boxstyle="round,pad=0.0,rounding_size=0.003",
        facecolor=color,
        edgecolor="none",
        transform=fig.transFigure,
        clip_on=False,
        zorder=10,
    )
    fig.patches.append(pill)
    fig.text(
        x0 + pill_w * 0.5,
        y_fig,
        str(number),
        color="#FFFFFF",
        fontsize=fontsize - 0.7,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=11,
    )
    fig.text(
        x0 + pill_w + 0.008,
        y_fig,
        title,
        color=PAL["INK"],
        fontsize=fontsize,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=11,
    )
    # Sleek thin underline directly below the banner running full chapter span x0..x1
    rule_y = y_fig - pill_h * 0.5 - 0.0038
    line_accent = plt.Line2D(
        [x0, x0 + 0.16],
        [rule_y, rule_y],
        color=color,
        linewidth=1.35,
        transform=fig.transFigure,
        clip_on=False,
        zorder=9,
    )
    line_rest = plt.Line2D(
        [x0 + 0.16, x1],
        [rule_y, rule_y],
        color=PAL["HAIRLINE"],
        linewidth=0.75,
        transform=fig.transFigure,
        clip_on=False,
        zorder=8,
    )
    fig.lines.extend([line_accent, line_rest])


def add_tile_pill(
    ax: plt.Axes,
    text: str,
    bg_color: str,
    text_color: str = "#FFFFFF",
    *,
    loc: str = "above",
    fontsize: float = 6.7,
    height: float = 0.135,
    subtext: str | None = None,
) -> None:
    """Attach a crisp flush editorial header strip onto a microscopy tile.

    `loc='above'` places a flush solid header pill immediately above the tile top edge
    (100% of tissue pixels remain unobstructed); `loc='top'` overlays a translucent top strip.
    """
    if loc == "above":
        y0 = 1.012
        rect = FancyBboxPatch(
            (0.0, y0),
            1.0,
            height,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=bg_color,
            edgecolor="none",
            transform=ax.transAxes,
            clip_on=False,
            zorder=12,
        )
        ax.add_patch(rect)
        ax.text(
            0.5,
            y0 + height * 0.50,
            text,
            transform=ax.transAxes,
            color=text_color,
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            clip_on=False,
            zorder=13,
        )
        if subtext:
            ax.text(
                0.5,
                y0 + height + 0.032,
                subtext,
                transform=ax.transAxes,
                color=PAL["SLATE"],
                fontsize=fontsize - 0.55,
                ha="center",
                va="bottom",
                clip_on=False,
                zorder=13,
            )
    else:
        rect = Rectangle(
            (0.0, 1.0 - height),
            1.0,
            height,
            facecolor=bg_color,
            edgecolor="none",
            alpha=0.84,
            transform=ax.transAxes,
            zorder=12,
        )
        ax.add_patch(rect)
        ax.text(
            0.5,
            1.0 - height * 0.50,
            text,
            transform=ax.transAxes,
            color=text_color,
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=13,
        )


def draw_raincloud_h(
    ax: plt.Axes,
    y_pos: float,
    vals: np.ndarray,
    color: str,
    *,
    fill_color: str | None = None,
    height: float = 0.34,
    rng: np.random.Generator | None = None,
    dot_size: float = 8.5,
    mean_ci: tuple[float, float, float] | None = None,
    diamond_x: float | None = None,
) -> None:
    """Draw a sleek Nature-style horizontal raincloud: upper KDE half-violin + lower dot strip + mean/CI."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    fc = fill_color if fill_color is not None else color
    if len(v) >= 4 and np.std(v) > 1e-6:
        lo_g, hi_g = float(np.min(v)), float(np.max(v))
        pad = 0.14 * max(hi_g - lo_g, 0.05)
        xs = np.linspace(lo_g - pad, hi_g + pad, 140)
        kde = gaussian_kde(v, bw_method="scott")
        dens = kde(xs)
        dmax = float(np.max(dens))
        if dmax > 0:
            ys = y_pos + 0.04 + (dens / dmax) * height
            ax.fill_between(xs, y_pos + 0.04, ys, color=fc, alpha=0.30, linewidth=0, zorder=2)
            ax.plot(xs, ys, color=color, linewidth=0.90, alpha=0.82, zorder=3)

    if rng is None:
        rng = np.random.default_rng(39)
    jit = rng.uniform(-0.22, -0.05, size=len(v))
    ax.scatter(
        v,
        y_pos + jit,
        s=dot_size,
        color=color,
        alpha=0.42,
        edgecolors="#FFFFFF",
        linewidths=0.22,
        zorder=3,
    )

    if mean_ci is not None:
        mu, ci_lo, ci_hi = mean_ci
        ax.errorbar(
            mu,
            y_pos + 0.02,
            xerr=[[max(0.0, mu - ci_lo)], [max(0.0, ci_hi - mu)]],
            fmt="o",
            color=color,
            ms=4.8,
            elinewidth=1.65,
            capsize=2.2,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            zorder=6,
        )
    if diamond_x is not None:
        ax.scatter(
            [diamond_x],
            [y_pos - 0.13],
            marker="D",
            s=20,
            facecolors="#FFFFFF",
            edgecolors=color,
            linewidths=1.05,
            zorder=6,
        )


def add_panel_tag(
    ax: plt.Axes,
    letter: str,
    dx: float = -0.10,
    dy: float = 1.06,
    fontsize: float = 11.0,
    *,
    fig_aligned: bool = False,
    fig_dx: float = -0.014,
    fig_dy: float = 0.008,
) -> Text:
    """Place a bold lowercase Nature Methods panel tag (a-o) cleanly outside the axes.

    When `fig_aligned=True` (recommended for square `aspect='equal'` microscopy tiles),
    places the label in figure coordinates anchored to the upper-left corner of `ax.get_position()`,
    guaranteeing aligned row/column tags regardless of image aspect padding.
    """
    if fig_aligned:
        ax.apply_aspect()
        pos = ax.get_position()
        txt = ax.figure.text(
            pos.x0 + fig_dx,
            pos.y1 + fig_dy,
            letter,
            fontsize=fontsize,
            fontweight="bold",
            color=PAL["INK"],
            ha="left",
            va="bottom",
        )
    else:
        txt = ax.text(
            dx,
            dy,
            letter,
            transform=ax.transAxes,
            fontsize=fontsize,
            fontweight="bold",
            color=PAL["INK"],
            ha="left",
            va="bottom",
        )
    return txt


def add_scale_bar(
    ax: plt.Axes,
    length_um: float,
    mpp: float,
    color: str = "white",
    loc: str = "lower right",
    pad_px: float | None = 12.0,
    *,
    pad_frac: float = 0.045,
    fontsize: float = 6.2,
    bar_lw: float = 2.2,
    label: str | None = None,
) -> None:
    """Draw a calibrated physical scale bar with a subtle readable pill backdrop."""
    if mpp <= 0:
        raise ValueError(f"Invalid mpp={mpp}")
    length_px = float(length_um) / float(mpp)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    span_x = abs(x1 - x0)
    span_y = abs(y1 - y0)
    y_inverted = y0 > y1  # True for imshow origin='upper'
    pad_x = float(pad_px) if pad_px is not None else pad_frac * span_x
    pad_y = float(pad_px) if pad_px is not None else pad_frac * span_y

    if "right" in loc:
        bx1 = xmax - pad_x
        bx0 = bx1 - length_px
    else:
        bx0 = xmin + pad_x
        bx1 = bx0 + length_px

    if "lower" in loc:
        by = (ymax - pad_y) if y_inverted else (ymin + pad_y)
        ty_off = -0.022 * span_y if y_inverted else 0.022 * span_y
        va = "bottom"
    else:
        by = (ymin + pad_y) if y_inverted else (ymax - pad_y)
        ty_off = 0.022 * span_y if y_inverted else -0.022 * span_y
        va = "top"

    dark_bg = color.lower() in ("white", "#ffffff", "#fff", "w")
    pill_fc = "#0B121C" if dark_bg else "#FFFFFF"
    pill_ec = "none"

    pad_y_box = 0.018 * span_y
    pad_x_box = 0.022 * span_x
    lbl_text = label if label is not None else f"{int(round(length_um))} µm"

    # Backdrop pill behind bar + text
    box_h = 0.092 * span_y
    box_w = max(length_px + 2 * pad_x_box, 0.23 * span_x)
    cx = 0.5 * (bx0 + bx1)
    box_x = cx - 0.5 * box_w
    if "lower" in loc:
        box_y = (by - box_h + pad_y_box) if y_inverted else (by - pad_y_box)
    else:
        box_y = (by - pad_y_box) if y_inverted else (by - box_h + pad_y_box)

    pill = FancyBboxPatch(
        (box_x, box_y),
        box_w,
        box_h,
        boxstyle=f"round,pad=0.0,rounding_size={0.012 * span_y:.4f}",
        facecolor=pill_fc,
        edgecolor=pill_ec,
        alpha=0.68 if dark_bg else 0.86,
        zorder=18,
    )
    ax.add_patch(pill)
    ax.plot([bx0, bx1], [by, by], color=color, lw=bar_lw, solid_capstyle="butt", zorder=19)
    txt = ax.text(
        cx,
        by + ty_off,
        lbl_text,
        color=color,
        fontsize=fontsize,
        fontweight="bold",
        ha="center",
        va=va,
        zorder=20,
    )
    setattr(txt, "_ignore_overlap_audit", True)


def save_main_figure(
    fig: plt.Figure,
    stem: str,
    *,
    dpi: int = 300,
    pad_inches: float = 0.14,
) -> tuple[Path, Path]:
    """Save lossless PDF and 300-dpi PNG to `results/main_figures/{stem}.{png,pdf}`."""
    MAIN_FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = MAIN_FIG_DIR / f"{stem}.png"
    pdf_path = MAIN_FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches, facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches, facecolor="#FFFFFF")
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# 3. Authentic Real Tissue, mIF, Triad, Witness & Lung Core Loaders
# ---------------------------------------------------------------------------

@dataclass
class ExampleTissue:
    cohort: str
    field: str
    site: str
    mpp: float
    rgb: np.ndarray        # (H, W, 3) uint8
    dna: np.ndarray        # (H, W)
    cd3: np.ndarray        # (H, W)
    cd20: np.ndarray       # (H, W)
    vm: np.ndarray         # (11, 2, H, W) float32; channel 0 = vm_CD3, channel 1 = vm_CD45
    shifts: np.ndarray     # (11, 2) int64
    xy_px: np.ndarray      # (n, 2) float64 pixel coordinates in tile frame
    cid: np.ndarray        # (n,) int64
    graph: ident.FieldGraph

    @property
    def vm_cd3(self) -> np.ndarray:
        """11-shift VirTues-M2 virtual CD3 maps, shape (11, H, W)."""
        return self.vm[:, 0]

    @property
    def vm_cd45(self) -> np.ndarray:
        """11-shift VirTues-M2 virtual CD45 maps, shape (11, H, W)."""
        return self.vm[:, 1]


@dataclass
class TriadExample:
    rgb: np.ndarray          # (128, 128, 3) uint8
    planes: np.ndarray       # (4, 128, 128) float64
    plane_names: tuple[str, str, str, str]
    centres: np.ndarray      # (3, 2) pixel coords for T, B, C
    roles: tuple[str, str, str]
    values: np.ndarray       # (3, 4) cell means
    mpp: float
    quad: int
    field: str
    site: str


@dataclass
class OrionWitnessBundle:
    tissue: ExampleTissue
    y_true: np.ndarray       # (n,) int8
    y_pred_vm: np.ndarray    # (n,) int8
    witness_min: np.ndarray  # (n,) int8
    witness_max: np.ndarray  # (n,) int8
    fp: int
    fn: int
    D_true: float
    D_pred: float
    L_dual: float
    L_primal: float
    U_primal: float
    U_dual: float
    status: str
    flipped_pred: np.ndarray  # indices where y_pred_vm != y_true
    flipped_min: np.ndarray   # indices where witness_min != y_pred_vm
    flipped_max: np.ndarray   # indices where witness_max != y_pred_vm


@dataclass
class LungCoreSpatial:
    core_id: str
    site: str
    polygon_um: Any          # Shapely Polygon / MultiPolygon scaled to um
    cells_df: pd.DataFrame   # columns: cid, x_um, y_um, inside, role, ck0, core
    xy_c: np.ndarray         # (n_C, 2) all non-T/B cells (role == 'C') in um
    xy_t: np.ndarray         # (n_T, 2) T-cell um
    xy_b: np.ndarray         # (n_B, 2) B-cell um
    fields_df: pd.DataFrame  # m6_niche_fields rows for this core (0-20um)
    inside_contained: int
    inside_total: int
    xy_ep: np.ndarray        # (n_Ep, 2) inside & role == 'C' & ck0 == 1 (CK+ epithelial candidates)
    xy_other: np.ndarray     # (n_Other, 2) inside & role == 'C' & ck0 == 0 (non-epithelial/stromal)


def load_example_tissue(
    cohort: str,
    *,
    fields_cache: Sequence[ident.FieldGraph] | None = None,
) -> ExampleTissue:
    """Load real H&E, mIF, 11-shift VirTues-M2 planes and verified FieldGraph for a cohort."""
    if cohort not in ("Orion", "Haist", "Schurch"):
        raise ValueError(f"Unsupported cohort={cohort!r}; expected Orion/Haist/Schurch.")
    npz_path = R38_DATA / f"example_{cohort}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing authentic tissue archive: {npz_path}")

    with np.load(npz_path, allow_pickle=True) as z:
        field_id = str(z["field"])
        site = str(z["site"])
        mpp = float(z["mpp"])
        rgb = np.array(z["rgb"], dtype=np.uint8)
        dna = np.array(z["dna"], dtype=np.float64)
        cd3 = np.array(z["cd3"], dtype=np.float64)
        cd20 = np.array(z["cd20"], dtype=np.float64)
        vm = np.array(z["vm"], dtype=np.float32)
        shifts = np.array(z["shifts"], dtype=np.int64)
        xy_px = np.array(z["xy"], dtype=np.float64)
        cid = np.array(z["cid"], dtype=np.int64)

    fields = fields_cache if fields_cache is not None else ident.load_fields(
        studies=(cohort,), verify_against_r38=False
    )
    matches = [g for g in fields if g.study == cohort and g.field == field_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 FieldGraph for ({cohort}, {field_id}), found {len(matches)}")
    graph = matches[0]

    # Strict 1-to-1 cell ID and physical geometry alignment verification
    if not np.array_equal(cid, graph.cid):
        raise ValueError(f"cid mismatch between {npz_path.name} and FieldGraph ({cohort}, {field_id})")
    rel_npz = (xy_px - xy_px[0]) * mpp
    rel_graph = graph.xy - graph.xy[0]
    max_xy_err = float(np.max(np.abs(rel_npz - rel_graph)))
    if max_xy_err > 1e-3:
        raise ValueError(f"Relative physical coordinate error {max_xy_err:.6f} um > 1e-3 um")

    return ExampleTissue(
        cohort=cohort,
        field=field_id,
        site=site,
        mpp=mpp,
        rgb=rgb,
        dna=dna,
        cd3=cd3,
        cd20=cd20,
        vm=vm,
        shifts=shifts,
        xy_px=xy_px,
        cid=cid,
        graph=graph,
    )


def load_triad_example() -> TriadExample:
    """Load authentic 128x128 Haist equidistant 3-cell H&E + 4 marker planes."""
    npz_path = R37_DATA / "triad_example.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing triad example archive: {npz_path}")
    with np.load(npz_path, allow_pickle=True) as z:
        return TriadExample(
            rgb=np.array(z["rgb"], dtype=np.uint8),
            planes=np.array(z["planes"], dtype=np.float64),
            plane_names=("actual_CD3", "actual_CD20", "vm_CD3", "vm_CD45"),
            centres=np.array(z["centres"], dtype=np.float64),
            roles=("T", "B", "C"),
            values=np.array(z["values"], dtype=np.float64),
            mpp=float(z["mpp"]),
            quad=int(z["quad"]),
            field=str(z["field"]),
            site=str(z["site"]),
        )


def _norm_channel(img: np.ndarray, p_lo: float, p_hi: float, gamma: float) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    lo, hi = np.percentile(arr, [p_lo, p_hi])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float64)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.power(scaled, gamma)


def render_mif_composite(
    dna: np.ndarray,
    cd3: np.ndarray,
    cd20: np.ndarray,
    *,
    p_lo: float = 3.0,
    p_hi: float = 99.4,
    gamma: float = 0.88,
) -> np.ndarray:
    """Render a crisp percentile-normalized luminous RGB multiplex fluorescence composite.

    Channel colors on #0B121C dark microscopy ground:
      DNA  -> #4DA6FF (soft azure nuclei)
      CD3  -> #22E58A (luminous emerald T cells)
      CD20 -> #FFB830 (warm amber B cells)
    """
    c_dna = _norm_channel(dna, p_lo, p_hi, gamma=1.00) * 0.72
    c_cd3 = _norm_channel(cd3, p_lo + 4.0, p_hi, gamma=gamma) * 1.05
    c_cd20 = _norm_channel(cd20, p_lo + 4.0, p_hi, gamma=gamma) * 1.05

    bg = np.array([0x0B, 0x12, 0x1C], dtype=np.float64) / 255.0
    col_dna = np.array([0x4D, 0xA6, 0xFF], dtype=np.float64) / 255.0
    col_cd3 = np.array([0x22, 0xE5, 0x8A], dtype=np.float64) / 255.0
    col_cd20 = np.array([0xFF, 0xB8, 0x30], dtype=np.float64) / 255.0

    # Screen-like soft additive blend prevents harsh white clipping where markers overlap
    rgb = np.zeros((*dna.shape, 3), dtype=np.float64)
    rgb += bg[None, None, :]
    for ch, col in ((c_dna, col_dna), (c_cd3, col_cd3), (c_cd20, col_cd20)):
        layer = np.clip(ch[:, :, None] * col[None, None, :], 0.0, 1.0)
        rgb = 1.0 - (1.0 - rgb) * (1.0 - layer)

    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def draw_spatial_graph_on_tissue(
    ax: plt.Axes,
    rgb: np.ndarray,
    xy_px: np.ndarray,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    labels: np.ndarray,
    *,
    highlight_nodes: Sequence[int] | np.ndarray | None = None,
    secondary_edges: tuple[np.ndarray, np.ndarray] | None = None,
    fade_he: float = 0.72,
    node_size: float = 28.0,
    show_scale_mpp: float | None = None,
    scale_um: float = 20.0,
    title: str | None = None,
    accent_color: str | None = None,
    scale_fontsize: float = 6.0,
) -> None:
    """Draw brightened H&E tissue with spatial graph edges, cobalt T / amber B nodes, and vermilion halos."""
    he = np.asarray(rgb, dtype=np.float64) / 255.0
    washed = np.clip(he * (1.0 - fade_he) + fade_he, 0.0, 1.0)
    ax.imshow(washed, origin="upper", interpolation="bilinear", zorder=1)

    pts = np.asarray(xy_px, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int8)
    eu = np.asarray(edges_u, dtype=np.int32)
    ev = np.asarray(edges_v, dtype=np.int32)

    # Optional secondary edges (e.g., 0-8 um close contacts or 6-NN extras)
    if secondary_edges is not None:
        su, sv = np.asarray(secondary_edges[0], dtype=np.int32), np.asarray(secondary_edges[1], dtype=np.int32)
        if len(su) > 0:
            segs_sec = np.stack([pts[su], pts[sv]], axis=1)
            ax.add_collection(LineCollection(
                segs_sec, colors=PAL["INDIGO"], linewidths=0.85, linestyles="--", alpha=0.65, zorder=2
            ))

    # Homotypic vs heterotypic primary edges
    if len(eu) > 0:
        het = lab[eu] != lab[ev]
        homo = ~het
        if np.any(homo):
            segs_homo = np.stack([pts[eu[homo]], pts[ev[homo]]], axis=1)
            ax.add_collection(LineCollection(
                segs_homo, colors="#94A3B8", linewidths=0.60, alpha=0.45, zorder=3
            ))
        if np.any(het):
            segs_het = np.stack([pts[eu[het]], pts[ev[het]]], axis=1)
            ax.add_collection(LineCollection(
                segs_het, colors=PAL["TEAL"], linewidths=1.35, alpha=0.92, zorder=4
            ))

    # Nodes: Sapphire circles for T (1), Warm Amber squares for B (0) with crisp white borders
    t_mask = lab == 1
    b_mask = lab == 0
    if np.any(t_mask):
        ax.scatter(
            pts[t_mask, 0], pts[t_mask, 1],
            s=node_size, marker="o", facecolor=PAL["SAPPHIRE"], edgecolor="#FFFFFF",
            linewidths=0.75, zorder=6,
        )
    if np.any(b_mask):
        ax.scatter(
            pts[b_mask, 0], pts[b_mask, 1],
            s=node_size * 0.96, marker="s", facecolor=PAL["AMBER"], edgecolor="#FFFFFF",
            linewidths=0.75, zorder=7,
        )

    # Vermilion highlight halos for misclassified / flipped / witness nodes
    if highlight_nodes is not None and len(highlight_nodes) > 0:
        hi = np.asarray(highlight_nodes, dtype=np.int64)
        ax.scatter(
            pts[hi, 0], pts[hi, 1],
            s=node_size * 2.55, marker="o", facecolor="none", edgecolor=PAL["VERMILION"],
            linewidths=1.35, zorder=8,
        )

    h, w = rgb.shape[:2]
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for name, sp in ax.spines.items():
        sp.set_visible(True)
        if accent_color is not None and name == "top":
            sp.set_color(accent_color)
            sp.set_linewidth(2.2)
        else:
            sp.set_color(PAL["HAIRLINE"])
            sp.set_linewidth(0.65)

    if show_scale_mpp is not None:
        add_scale_bar(ax, length_um=scale_um, mpp=show_scale_mpp, color=PAL["INK"], loc="lower right", fontsize=scale_fontsize)
    if title:
        ax.set_title(title, pad=4.0)


def compute_orion_witnesses(*, tissue: ExampleTissue | None = None) -> OrionWitnessBundle:
    """Solve exact MILP opposite-sign witnesses on authentic Orion CRC field 6d961049b5b6."""
    tis = tissue if tissue is not None else load_example_tissue("Orion")
    g = tis.graph
    y_true = g.y_true.astype(np.int8)
    k_true = int(y_true.sum())
    y_pred = ident.ranked_labels(g.scores["vm_CD3"], k_true, g.ties).astype(np.int8)
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    res = ident.solve_bounds(
        g, y_pred, mode="inverse", b_fp=fp, b_fn=fn, exact_counts=True, need_tight_bounds=True
    )
    if res.witness_min is None or res.witness_max is None:
        raise RuntimeError("MILP did not return constructive witnesses on Orion 6d961049b5b6.")

    w_min = res.witness_min.astype(np.int8)
    w_max = res.witness_max.astype(np.int8)
    d_true = float(ident.mixing_stats(g, y_true)["D"])
    d_pred = float(ident.mixing_stats(g, y_pred)["D"])

    # Strict witness verification
    if abs(float(ident.mixing_stats(g, w_min)["D"]) - res.L_primal) > 1e-9:
        raise RuntimeError("witness_min D mismatch vs L_primal")
    if abs(float(ident.mixing_stats(g, w_max)["D"]) - res.U_primal) > 1e-9:
        raise RuntimeError("witness_max D mismatch vs U_primal")

    return OrionWitnessBundle(
        tissue=tis,
        y_true=y_true,
        y_pred_vm=y_pred,
        witness_min=w_min,
        witness_max=w_max,
        fp=fp,
        fn=fn,
        D_true=d_true,
        D_pred=d_pred,
        L_dual=float(res.L_dual),
        L_primal=float(res.L_primal),
        U_primal=float(res.U_primal),
        U_dual=float(res.U_dual),
        status=str(res.status),
        flipped_pred=np.flatnonzero(y_pred != y_true),
        flipped_min=np.flatnonzero(w_min != y_pred),
        flipped_max=np.flatnonzero(w_max != y_pred),
    )


def load_lung_core_spatial(core_id: str | None = None) -> LungCoreSpatial:
    """Load authentic human lung tumor core WKB polygon (scaled mm->um) and Epithelial/T/B cells."""
    cid = DEFAULT_LUNG_CORE if core_id is None else str(core_id)
    cells_path = NICHE_DATA / "cells.csv.gz"
    masks_path = NICHE_DATA / "masks.npz"
    niche_fields_path = RESULTS / "m6_niche_fields.csv.gz"
    if not cells_path.exists() or not masks_path.exists():
        raise FileNotFoundError(f"Missing lung niche files under {NICHE_DATA}")

    cells_all = pd.read_csv(cells_path)
    sub = cells_all[cells_all["core"] == cid].copy().reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"Lung core {cid!r} not found in {cells_path}")

    with np.load(masks_path, allow_pickle=True) as nm:
        if cid not in nm.files:
            raise ValueError(f"Lung core {cid!r} not found in {masks_path}")
        geom_mm = wkb.loads(bytes(nm[cid].tobytes()))

    # WKB masks are stored in millimeters; scale x1000.0 to match cells.csv.gz (x_um, y_um)
    geom_um = shp_scale(geom_mm, xfact=1000.0, yfact=1000.0, origin=(0.0, 0.0))

    # Strict geometric containment verification on inside==True cells
    pg = prep(geom_um.buffer(1e-3))
    ins = sub[sub["inside"].astype(bool)]
    n_in = len(ins)
    n_ok = int(sum(pg.contains(Point(float(x), float(y))) for x, y in zip(ins["x_um"], ins["y_um"])))
    if n_in > 0 and n_ok < int(0.99 * n_in):
        raise RuntimeError(
            f"Polygon-vs-cell um alignment check failed on core {cid}: {n_ok}/{n_in} inside."
        )

    nf = pd.read_csv(niche_fields_path)
    fsub = nf[(nf["core"] == cid) & (nf["graph"] == "0-20um")].copy().reset_index(drop=True)
    site = str(fsub["site"].iloc[0]) if len(fsub) > 0 else "Lung"

    inside_mask = sub["inside"].astype(bool)
    ck_mask = sub["ck0"].astype(int) == 1
    role_c = sub["role"] == "C"
    xy_c = sub.loc[role_c, ["x_um", "y_um"]].to_numpy(dtype=np.float64)
    xy_ep = sub.loc[inside_mask & role_c & ck_mask, ["x_um", "y_um"]].to_numpy(dtype=np.float64)
    xy_other = sub.loc[inside_mask & role_c & (~ck_mask), ["x_um", "y_um"]].to_numpy(dtype=np.float64)
    xy_t = sub.loc[inside_mask & (sub["role"] == "T"), ["x_um", "y_um"]].to_numpy(dtype=np.float64)
    xy_b = sub.loc[inside_mask & (sub["role"] == "B"), ["x_um", "y_um"]].to_numpy(dtype=np.float64)

    return LungCoreSpatial(
        core_id=cid,
        site=site,
        polygon_um=geom_um,
        cells_df=sub,
        xy_c=xy_c,
        xy_t=xy_t,
        xy_b=xy_b,
        fields_df=fsub,
        inside_contained=n_ok,
        inside_total=n_in,
        xy_ep=xy_ep,
        xy_other=xy_other,
    )


def plot_shapely_polygon(
    ax: plt.Axes,
    geom: Any,
    *,
    facecolor: str = PAL["BG_TINT"],
    edgecolor: str = PAL["SLATE"],
    linewidth: float = 0.85,
    alpha: float = 0.90,
    zorder: int = 1,
) -> None:
    """Plot a Shapely Polygon or MultiPolygon (with optional holes) cleanly onto `ax`."""
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for poly in polys:
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        ax.add_patch(MplPolygon(
            ext, closed=True, facecolor=facecolor, edgecolor=edgecolor,
            linewidth=linewidth, alpha=alpha, zorder=zorder,
        ))
        for interior in poly.interiors:
            hole = np.asarray(interior.coords, dtype=np.float64)
            ax.add_patch(MplPolygon(
                hole, closed=True, facecolor="#FFFFFF", edgecolor=edgecolor,
                linewidth=linewidth * 0.75, alpha=1.0, zorder=zorder + 0.1,
            ))


# ---------------------------------------------------------------------------
# 4. Programmatic Anti-Overlap Auditor & 4-Quadrant High-Res Slicer
# ---------------------------------------------------------------------------

def _iter_visible_texts(fig: plt.Figure) -> list[tuple[int, Text]]:
    items: list[tuple[int, Text]] = []
    seen: set[int] = set()

    def _add(ax_idx: int, t: Text) -> None:
        if id(t) in seen:
            return
        seen.add(id(t))
        if not t.get_visible():
            return
        if getattr(t, "_ignore_overlap_audit", False):
            return
        txt = t.get_text().strip()
        if not txt:
            return
        items.append((ax_idx, t))

    for ax_idx, ax in enumerate(fig.axes):
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
            _add(ax_idx, t)
        for t in ax.texts:
            _add(ax_idx, t)
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            _add(ax_idx, t)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                _add(ax_idx, t)
            if leg.get_title() is not None:
                _add(ax_idx, leg.get_title())
    for t in fig.texts:
        _add(-1, t)
    return items


def audit_text_overlaps(
    fig: plt.Figure,
    min_overlap_px: float = 4.0,
) -> list[dict[str, Any]]:
    """Audit all visible text bounding boxes in display pixels and report overlapping pairs."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = _iter_visible_texts(fig)

    boxes: list[tuple[int, str, float, float, float, float]] = []
    for ax_idx, t in items:
        try:
            bb = t.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        boxes.append((ax_idx, t.get_text().replace("\n", " "), float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)))

    overlaps: list[dict[str, Any]] = []
    n = len(boxes)
    for i in range(n):
        ai, ti, x0i, y0i, x1i, y1i = boxes[i]
        for j in range(i + 1, n):
            aj, tj, x0j, y0j, x1j, y1j = boxes[j]
            ow = min(x1i, x1j) - max(x0i, x0j)
            if ow <= 1.0:
                continue
            oh = min(y1i, y1j) - max(y0i, y0j)
            if oh <= 1.0:
                continue
            area = ow * oh
            if area >= min_overlap_px:
                overlaps.append({
                    "ax1": ai,
                    "ax2": aj,
                    "text1": ti[:60],
                    "text2": tj[:60],
                    "overlap_w_px": round(ow, 1),
                    "overlap_h_px": round(oh, 1),
                    "overlap_area_px": round(area, 1),
                })

    overlaps.sort(key=lambda d: d["overlap_area_px"], reverse=True)
    return overlaps


def export_quadrants(
    png_path: str | Path,
    out_dir: str | Path,
    *,
    overlap_frac: float = 0.05,
) -> dict[str, Path]:
    """Slice a full-page 300-dpi PNG into 4 crisp overlapping quadrants (TL, TR, BL, BR) for QA."""
    src = Path(png_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        w, h = im.size
        mx = int(round(w * (0.5 + overlap_frac)))
        mx_lo = int(round(w * (0.5 - overlap_frac)))
        my = int(round(h * (0.5 + overlap_frac)))
        my_lo = int(round(h * (0.5 - overlap_frac)))
        crops = {
            "TL": (0, 0, mx, my),
            "TR": (mx_lo, 0, w, my),
            "BL": (0, my_lo, mx, h),
            "BR": (mx_lo, my_lo, w, h),
        }
        out: dict[str, Path] = {}
        for tag, box in crops.items():
            p = dst / f"{src.stem}_{tag}.png"
            im.crop(box).save(p)
            out[tag] = p
    return out


# ---------------------------------------------------------------------------
# Self-test CLI
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    set_editorial_style()
    fields = ident.load_fields(verify_against_r38=False)

    print("=== 1. Real Tissue Loaders & Strict cid/xy Verification ===")
    tissues = {}
    for cohort in ("Orion", "Haist", "Schurch"):
        tis = load_example_tissue(cohort, fields_cache=fields)
        tissues[cohort] = tis
        mif = render_mif_composite(tis.dna, tis.cd3, tis.cd20)
        assert mif.shape == tis.rgb.shape and mif.dtype == np.uint8
        print(
            f"  {cohort}: field={tis.field} ({tis.site}), rgb={tis.rgb.shape}, mpp={tis.mpp}, "
            f"n={tis.graph.n}, m={tis.graph.m}, vm={tis.vm.shape}, mIF_rgb_range=[{mif.min()},{mif.max()}]"
        )

    print("=== 2. Triad Example ===")
    tr = load_triad_example()
    print(f"  triad: field={tr.field} ({tr.site}), rgb={tr.rgb.shape}, planes={tr.planes.shape}, "
          f"vm_CD3(T,B,C)={np.round(tr.values[:, 2], 4).tolist()}")

    print("=== 3. Exact Orion MILP Witnesses ===")
    ow = compute_orion_witnesses(tissue=tissues["Orion"])
    print(
        f"  Orion {ow.tissue.field}: k={int(ow.y_true.sum())}/{ow.tissue.graph.n}, FP={ow.fp}, FN={ow.fn}, "
        f"D_true={ow.D_true:+.4f}, D_pred={ow.D_pred:+.4f}, "
        f"MILP=[{ow.L_dual:+.4f}, {ow.U_dual:+.4f}] ({ow.status}), "
        f"flips(pred/min/max)={len(ow.flipped_pred)}/{len(ow.flipped_min)}/{len(ow.flipped_max)}"
    )

    print("=== 4. Authentic Lung Core Spatial & WKB Alignment ===")
    lc = load_lung_core_spatial()
    print(
        f"  Lung core={lc.core_id} ({lc.site}), geom={lc.polygon_um.geom_type}, "
        f"bounds_um={tuple(round(v, 1) for v in lc.polygon_um.bounds)}, "
        f"C={len(lc.xy_c)}, T={len(lc.xy_t)}, B={len(lc.xy_b)}, "
        f"inside_contained={lc.inside_contained}/{lc.inside_total} "
        f"({100.0 * lc.inside_contained / max(1, lc.inside_total):.2f}%), "
        f"m6_fields={len(lc.fields_df)}, mean_D={lc.fields_df['D_true'].mean():+.4f}"
    )

    print("=== 5. Rendering + Anti-Overlap Auditor + Quadrant Slicer ===")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    axes[0].imshow(render_mif_composite(ow.tissue.dna, ow.tissue.cd3, ow.tissue.cd20))
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].set_title("Orion mIF (DNA/CD3/CD20)")
    add_scale_bar(axes[0], 20.0, ow.tissue.mpp, color="white")
    add_panel_tag(axes[0], "a", fig_aligned=True)

    draw_spatial_graph_on_tissue(
        axes[1], ow.tissue.rgb, ow.tissue.xy_px, ow.tissue.graph.edges_u, ow.tissue.graph.edges_v,
        ow.witness_min, highlight_nodes=ow.flipped_min, show_scale_mpp=ow.tissue.mpp,
        title=f"Witness min (D={ow.L_primal:+.3f})",
    )
    add_panel_tag(axes[1], "b", fig_aligned=True)

    plot_shapely_polygon(axes[2], lc.polygon_um)
    axes[2].scatter(lc.xy_c[:, 0], lc.xy_c[:, 1], s=0.35, color=PAL["SAND"], alpha=0.45, rasterized=True)
    axes[2].scatter(lc.xy_t[:, 0], lc.xy_t[:, 1], s=1.4, color=PAL["TEAL"], alpha=0.80, rasterized=True)
    axes[2].set_aspect("equal")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    axes[2].set_title(f"Lung {lc.core_id} ({lc.site})")
    add_panel_tag(axes[2], "c", fig_aligned=True)

    fig.subplots_adjust(wspace=0.14)
    overlaps = audit_text_overlaps(fig)
    print(f"  audit_text_overlaps (clean figure): {len(overlaps)} overlaps")
    assert len(overlaps) == 0, f"Unexpected overlaps: {overlaps}"

    # Verify auditor catches an intentional overlap
    axes[0].text(0.5, 0.5, "INTENTIONAL_OVERLAP_A", transform=axes[0].transAxes, ha="center", va="center", fontsize=10)
    axes[0].text(0.5, 0.5, "INTENTIONAL_OVERLAP_B", transform=axes[0].transAxes, ha="center", va="center", fontsize=10)
    caught = audit_text_overlaps(fig)
    print(f"  audit_text_overlaps (injected collision): {len(caught)} caught -> {caught[0]}")
    assert len(caught) >= 1

    # Test quadrant slicer inside ephemeral TemporaryDirectory (never pollutes workspace)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="r39_style_smoke_") as td:
        tmp_dir = Path(td)
        tmp_png = tmp_dir / "smoke.png"
        fig.savefig(tmp_png, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)
        quads = export_quadrants(tmp_png, tmp_dir)
        print(f"  export_quadrants: { {k: p.name for k, p in quads.items()} }")
        assert len(quads) == 4 and all(p.exists() for p in quads.values())
    print("ALL MAIN_FIG_STYLE SMOKE TESTS PASSED.")


if __name__ == "__main__":
    _smoke_test()

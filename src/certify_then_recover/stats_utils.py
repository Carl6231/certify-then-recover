"""Patient-level statistical utilities for Round 39 (NaN-safe Holm, 20k bootstrap, exact sign-flip)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

# Editable checkouts keep the tables beside src/. Wheels use the working directory.
_SOURCE = Path(__file__).resolve().parents[1]
ROOT = _SOURCE.parent if _SOURCE.name == "src" else Path.cwd()
BENCHMARK_ROOT = Path(os.environ.get("CTR_BENCHMARK_ROOT", ROOT / "data")).expanduser().absolute()
R37_RESULTS = BENCHMARK_ROOT / "round37_marker_localization_20261213" / "results"
R38_RESULTS = BENCHMARK_ROOT / "round38_spatial_errors_20261215" / "results"
RESULTS = Path(os.environ.get("CTR_RESULTS_DIR", ROOT / "results")).expanduser().absolute()
STUDIES = ("Orion", "Schurch", "Haist")


def seed(tag: object) -> int:
    """Deterministic 64-bit integer seed from an arbitrary tag."""
    return int.from_bytes(hashlib.sha256(("20261215:" + str(tag)).encode()).digest()[:8], "little")


def ci(values: Sequence[float] | np.ndarray, tag: object, nboot: int = 20000) -> tuple[float, float, float]:
    """Patient-level nonparametric bootstrap mean and 95% percentile CI (NaN-dropping)."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.ndim != 1 or len(a) == 0:
        return (np.nan, np.nan, np.nan)
    if len(a) < 2:
        return (float(a.mean()), np.nan, np.nan)
    rng = np.random.default_rng(seed(tag))
    chunks = []
    batch = 2000
    for j in range(0, nboot, batch):
        m = min(nboot - j, batch)
        idx = rng.integers(len(a), size=(m, len(a)))
        chunks.append(a[idx].mean(axis=1))
    means = np.concatenate(chunks)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(a.mean()), float(lo), float(hi))


def flip(values: Sequence[float] | np.ndarray, tag: object, draws: int = 49999) -> float:
    """Two-sided paired sign-flip test (exact enumeration for n<=17, Monte Carlo otherwise)."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return np.nan
    a = a[np.abs(a) > 1e-13]
    if len(a) == 0:
        return 1.0
    observed = abs(float(a.sum())) - 1e-11
    if len(a) <= 17:
        sums = np.array([0.0], dtype=float)
        for delta in a:
            sums = np.concatenate([sums + delta, sums - delta])
        return float(np.mean(np.abs(sums) >= observed))
    rng = np.random.default_rng(seed(tag))
    count = 0
    batch = 2000
    for j in range(0, draws, batch):
        m = min(draws - j, batch)
        signs = 2 * rng.integers(2, size=(m, len(a)), dtype=np.int8) - 1
        count += int((np.abs((signs * a).sum(axis=1)) >= observed).sum())
    return float((1 + count) / (1 + draws))


def holm(p: Sequence[float] | np.ndarray) -> np.ndarray:
    """NaN-safe Holm-Bonferroni step-down adjustment (only finite p-values count toward m)."""
    arr = np.asarray(p, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = arr[valid]
    order = np.argsort(pv, kind="mergesort")
    scaled = pv[order] * np.arange(m, 0, -1, dtype=float)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    out[valid] = adj
    return out


def sign_test(values: Sequence[float] | np.ndarray, tol: float = 1e-10) -> dict[str, float | int]:
    """Two-sided exact binomial sign test excluding exact zeros within tolerance."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    neg = int((a < -tol).sum())
    pos = int((a > tol).sum())
    zero = int(len(a) - neg - pos)
    p_sign = float(binomtest(neg, neg + pos).pvalue) if (neg + pos) > 0 else 1.0
    return {"negative": neg, "positive": pos, "zero": zero, "p_sign": p_sign}


def patient_weights(
    df: pd.DataFrame,
    patient_col: str = "patient",
    core_col: str | None = "core",
) -> np.ndarray:
    """Return per-field weights a_{pw} summing to 1 within each patient.

    When core_col is provided and present in df, matches Round 38 hierarchical
    weighting (equal weight per core within patient, equal weight per field within core).
    Otherwise assigns equal weight per field within patient.
    """
    if core_col is not None and core_col in df.columns:
        n_cores = df.groupby(patient_col)[core_col].transform("nunique").to_numpy(dtype=float)
        n_fields_in_core = df.groupby([patient_col, core_col])[patient_col].transform("size").to_numpy(dtype=float)
        w = 1.0 / (n_cores * n_fields_in_core)
    else:
        n_fields = df.groupby(patient_col)[patient_col].transform("size").to_numpy(dtype=float)
        w = 1.0 / n_fields
    return w


def patient_aggregate(
    df: pd.DataFrame,
    value_cols: Iterable[str],
    group_cols: Sequence[str] = ("study",),
    patient_col: str = "patient",
    core_col: str | None = "core",
) -> pd.DataFrame:
    """Hierarchically aggregate field-level metrics to one row per (group_cols, patient).

    NaN values are excluded per-column without zero-filling (re-normalizing weights over
    available finite observations within each core/patient).
    """
    cols = list(value_cols)
    grp = list(group_cols)
    levels_core = grp + [patient_col] + ([core_col] if (core_col and core_col in df.columns) else [])
    levels_pt = grp + [patient_col]
    if core_col and core_col in df.columns:
        core_df = df.groupby(levels_core, sort=False)[cols].mean().reset_index()
        pt_df = core_df.groupby(levels_pt, sort=False)[cols].mean().reset_index()
    else:
        pt_df = df.groupby(levels_pt, sort=False)[cols].mean().reset_index()
    counts = (
        df.groupby(levels_pt, sort=False)
        .agg(
            n_fields=("field", "size") if "field" in df.columns else (patient_col, "size"),
            n_cores=(core_col, "nunique") if (core_col and core_col in df.columns) else (patient_col, "size"),
        )
        .reset_index()
    )
    return pt_df.merge(counts, on=levels_pt, how="left", validate="one_to_one")

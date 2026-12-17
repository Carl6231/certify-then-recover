"""M8. Finite-population A minus B contrasts and registered region validation.

Run with python -m certify_then_recover.downstream_contrasts
All scale statistics are fractions. Multiply by 100 for percentage points.
Stage 1 is retrospective. Exact FP/FN equalities for oracle top_k (M2)
and measured FP/FN caps otherwise (M5) do not enter Stage 2. Lower/upper
dual bounds enclose the sharp extrema. Only a closed gap proves sharpness.
For stage 1, delta_min/delta_max are outer endpoints, attained_low/high
are witnesses. Type I/II fields compare Holm decisions with reference
measurements, not population truth. Replicate 0 denotes real scores.
Round 37 fitted morph_center by supervised T/B ridge regression. Its folds
are not nested in this analysis. Even half_count uses a supervised score.
For all scores top_k uses the true count and youden_z fits a threshold.

For stage 2, ht_e is M7 HT, e is its adaptive equal mixture. cgf, eb and
eb_opt use the M9 graph support and respectively the two-point CGF,
quadratic observed penalty and pointwise exact observed penalty. All report
separate 95% intervals. Each simulation row pools 30 fixed predictors with
1,000 verification draws each. Bias detection always tests that draw's
own proxy, never a mean over predictors. Node and fixed-control MSEs
are analytic. Sampling costs count cells for A and source windows for B.
ht_eb_opt uses the same masks and M9 enclosure with zero proxy control.

On the Orion graph, 16/23 patients (1,164 tiles) also occur in Round 38.
The 96.85 µm measurement squares have a 69.55 µm gap. Edges describe
regional enrichment, not cell-cell contact. VirTues-M2 queries KRT8
(P05787) against measured Pan-CK. Retrospective FP/FN caps certify 7/83
components and 0/23 patients on that axis. The measured reference ECDFs
are frozen from other folds before verification sampling.
"""
from __future__ import annotations

# Allow direct execution from an unpacked source tree.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import itertools
import math
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from certify_then_recover import active_audit as m6
from certify_then_recover import identification as ident
from certify_then_recover import multigraph_msight as m5
from certify_then_recover import recover_gppi as m7
from certify_then_recover import stats_utils as stats
from certify_then_recover.multigraph_msight import ANNULUS, CLINICAL, _require
from certify_then_recover.recover_gppi import CONTACT, D, check
from certify_then_recover.stats_utils import RESULTS, R37_RESULTS, patient_weights, seed

MODELS = ("vm_CD3", "projected_T", "morph_center", "actual_T")
RULES = ("top_k", "youden_z", "half_count")
REAL = tuple((m, r, 0) for m in MODELS for r in RULES)
SIM = tuple((m, r, j+1) for j in range(m7.REPS) for m, r in m7.SIM)
BOUND_COLS = ["L_dual", "L_primal", "U_primal", "U_dual"]
TOL = 1e-8
N_REAL, N_SIM = 10000, 1000


def save(frame, name):
    _require(name in ("biological_contrasts", "contrast_recovery", "multimodel_regions",
                      "verification_checks"), "unknown output")
    path = RESULTS / f"m8_{name}.csv"
    _require(not path.is_symlink() and not RESULTS.is_symlink(), "refusing symlink")
    pd.DataFrame(frame).to_csv(path, index=False, na_rep="NA")
    print(path.name, len(frame), flush=True)


def real_labels(fields, folds, preds):
    """Fit Youden thresholds on four folds. half_count only fixes the count."""
    for model in MODELS:
        scores = [g.scores[model] for g in fields]
        raw = [np.log1p(np.maximum(s, 0.)) if model == "actual_T" else s for s in scores]
        z = [(s-s.mean())/s.std() if s.std() > 1e-12 else np.zeros_like(s) for s in raw]
        for study in stats.STUDIES:
            idx = np.array([i for i, g in enumerate(fields) if g.study == study])
            for f in range(5):
                train, test = idx[folds[idx] != f], idx[folds[idx] == f]
                _require({fields[i].patient for i in train}.isdisjoint(
                    fields[i].patient for i in test), "OOF patient leakage")
                t = m5._youden_threshold(np.concatenate([z[i] for i in train]),
                                          np.concatenate([fields[i].y_true for i in train]))
                for i in test:
                    g = fields[i]
                    for rule, labels in (("youden_z", (z[i] > t).astype(np.int8)),
                                         ("half_count", ident.ranked_labels(raw[i], g.n//2, g.ties)),
                                         ("top_k", ident.ranked_labels(scores[i], int(g.y_true.sum()), g.ties))):
                        _require(np.array_equal(preds[i].setdefault((model, rule), labels), labels),
                                 f"M5 mismatch {model} {rule} {g.field}")
    return [np.column_stack([g.y_true]+[p[m, r] for m, r, _ in REAL])
            for g, p in zip(fields, preds, strict=True)]


def endpoints(checks):
    graphs = m5.load_graphs()
    folds, preds = m5.verified_predictions(graphs)
    labels = real_labels(graphs[ANNULUS], folds, preds)
    out = []
    for graph, est in ((ANNULUS, D), (CLINICAL, D), (CLINICAL, CONTACT)):
        fields = graphs[graph]
        ids = sorted(range(len(fields)), key=lambda i: (fields[i].study, fields[i].patient,
                                                         fields[i].core, fields[i].field))
        ep = m7.endpoint(checks, m7.population(m7.ALL, [fields[i] for i in ids]), graph,
                         est, REAL, [labels[i] for i in ids])
        ep.folds = folds[ids]
        out.append(ep)
    lung, _ = m6.load_niche()
    _require(len(lung) == 280 and sum(g.n for g in lung) == 7306, "lung field mismatch")
    out.append(m7.endpoint(checks, m7.population(m7.LUNG, lung), CLINICAL, D, SIM,
                           [m7.simulated_labels(g) for g in lung]))
    return out


def cached_bounds(ep, checks):
    """Re-use only matched inverse audits, including their open solver gaps."""
    shape = (len(ep.y), len(ep.keys))
    out = np.full((*shape, 4), np.nan)
    if ep.pop.name != m7.ALL:
        return out
    cols = "Delta" if ep.estimand == CONTACT else "D"
    refs = ["m5_msight_ftb_bounds"] if ep.estimand == CONTACT else ["m5_multigraph_fields"]
    if ep.graph == ANNULUS:
        refs.append("m2_field_bounds")
    fields = ep.pop.fields
    index = [(g.study, g.field) for g in fields]
    for ref in refs:
        data = pd.read_csv(RESULTS / (ref + ".csv.gz"), float_precision="round_trip")
        if ref.startswith("m2"):
            data = data.rename(columns={"inv_"+k:k for k in BOUND_COLS}).assign(rule="top_k")
        else:
            data = data[(data.graph == ep.graph) & (data.exact_counts == data.rule.eq("top_k"))]
        for (m, rule), group in data.groupby(["model", "rule"]):
            if (m, rule, 0) not in ep.keys:
                continue
            j = ep.keys.index((m, rule, 0))
            q = group.set_index(["study", "field"], verify_integrity=True).loc[index]
            errors = [m5.errors(z[:, j+1], g.y_true) for z, g in zip(ep.labels, fields)]
            _require(np.array_equal(q[["fp", "fn"]], errors) and
                     np.array_equal(q.m, [g.m for g in fields]) and
                     np.array_equal(q.n, ep.pop.n) and
                     np.array_equal(q.patient, [g.patient for g in fields]) and
                     np.array_equal(q.core, [g.core for g in fields]), "wrong reference field")
            if "test_fold" in q:
                _require(np.array_equal(q.test_fold, ep.folds), "wrong reference split")
            check(checks, f"cache_{ep.graph}_{ep.estimand}_{m}_{rule}",
                  q[[cols+"_true", cols+"_pred"]].to_numpy()-ep.values[:, [0, j+1]], n=len(q))
            out[:, j] = q[BOUND_COLS].to_numpy()
    return out


def solve_one(g, z, contact, exact, limit, force_milp=False):
    fp, fn = m5.errors(z, g.y_true)
    if not force_milp:
        states = m6._enumerate(g, z, np.flatnonzero(z), np.flatnonzero(z == 0),
                               fp, fn, exact, fp+fn, 8192 if contact else 16384)
        if states is not None:
            labels, d = states
            if contact:
                closed = m5._closed(g)
                k = labels.sum(1)
                interior = np.count_nonzero((1-labels).astype(float) @ closed.T == 0, axis=1)
                d = (k-interior)/np.maximum(k, 1) - m5._nulls(g)[k]
            return np.repeat([d.min(), d.max()], 2)
    kw = dict(exact_counts=exact, time_limit=limit, mip_rel_gap=0.)
    if contact:
        try:
            result = m5.solve_msight_bounds(g, z, fp, fn, **kw)
        except RuntimeError as exc:
            if "infeasible" not in str(exc).lower():
                raise
            return uncut_contact(g, z, fp, fn, exact, limit)
    else:
        result = ident.solve_bounds(g, z, mode="inverse", b_fp=fp, b_fn=fn,
                                    need_tight_bounds=True, **kw)
        _require(not result.infeasible, f"infeasible {g.field}")
    return np.array([getattr(result, k) for k in BOUND_COLS])


def uncut_contact(g, z, fp, fn, exact, limit):
    """A feasible labeling rules out status 2. Re-solve without M5's optional
    incumbent cut or presolve. Keep no dual from the failed formulation."""
    closed, mu = m5._closed(g), m5._nulls(g)
    obj, off, integral, ub, constraints, _ = m5._contact_milp(g, z, fp, fn, exact, closed, mu)
    candidates = [g.y_true, *m5._search(g, z, fp, fn, exact, closed, mu)]
    dual = []
    for sign in (1, -1):
        r = m5.milp(sign*obj, integrality=integral, bounds=m5.Bounds(0, ub),
                    constraints=constraints, options=dict(time_limit=max(1., limit),
                                                         presolve=False, mip_rel_gap=0.))
        _require(r.status in (0, 1), f"uncut mSIGHT: {r.message}")
        raw = getattr(r, "mip_dual_bound", None)
        dual.append(sign*raw+off if raw is not None and np.isfinite(raw) else -sign)
        if r.x is not None:
            candidates.append(np.rint(r.x[:g.n]).astype(np.int8))
    for y in candidates:
        a, b = m5.errors(z, y)
        _require(a <= fp and b <= fn and (not exact or (a, b) == (fp, fn)), "invalid witness")
    vals = [m5.delta_ftb(g, y) for y in candidates]
    return np.array([dual[0], min(vals), max(vals), dual[1]])


def solve_field(task):
    g, missing, contact, limit = task
    solved = {}
    for j, z, exact in missing:
        key = (z.tobytes(), exact)
        if key not in solved:
            solved[key] = solve_one(g, z, contact, exact, limit)
    return [(j, solved[z.tobytes(), exact]) for j, z, exact in missing]


def bound_array(ep, pool, checks, limit=.08):
    raw = cached_bounds(ep, checks)
    jobs = []
    for i, g in enumerate(ep.pop.fields):
        need = [(j, ep.labels[i][:, j+1], ep.keys[j][1] == "top_k")
                for j in np.flatnonzero(np.isnan(raw[i, :, 0]))]
        jobs.append((g, need, ep.estimand == CONTACT, limit))
    print("Bounds", ep.pop.name, ep.graph, ep.estimand, sum(len(j[1]) for j in jobs),
          "new field settings", flush=True)
    start = time.monotonic()
    for i, rows in enumerate(pool.map(solve_field, jobs)):
        for j, b in rows:
            raw[i, j] = b
        if (i+1) % 150 == 0:
            print(f"{i+1}/{len(jobs)} fields, {time.monotonic()-start:.1f}s", flush=True)
    return validated(ep, raw, checks)


def validated(ep, b, checks):
    tag = f"{ep.pop.name}_{ep.graph}_{ep.estimand}"
    _require(np.isfinite(b).all(), f"missing endpoints {tag}")
    err = max(0., float(-np.diff(b, axis=2).min()), float((b[:, :, 0]-ep.y[:, None]).max()),
              float((ep.y[:, None]-b[:, :, 3]).max()))
    check(checks, "field_enclosures_"+tag, err, TOL, n=b.shape[0]*b.shape[1])
    # Truth is itself feasible at the audited counts. Intersect the dual with
    # unconditional support and include this known witness on both primal sides.
    b[:, :, 0] = np.maximum(b[:, :, 0], ep.bounds[:, :1])
    b[:, :, 3] = np.minimum(b[:, :, 3], ep.bounds[:, 1:])
    b[:, :, 1] = np.minimum(b[:, :, 1], ep.y[:, None])
    b[:, :, 2] = np.maximum(b[:, :, 2], ep.y[:, None])
    _require(np.diff(b, axis=2).min() >= -TOL, "support ordering")
    b[:, :, 0] = np.minimum(b[:, :, 0], b[:, :, 1])
    b[:, :, 3] = np.maximum(b[:, :, 3], b[:, :, 2])
    return b


def all_bounds(eps, checks, workers=5):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [bound_array(ep, pool, checks) for ep in eps]


@dataclass
class Comparison:
    name: str
    design: str
    info: dict
    ids: np.ndarray
    starts: np.ndarray
    weights: np.ndarray
    within: np.ndarray
    flat: np.ndarray


def comparisons(ep):
    df = pd.DataFrame([(g.study, g.patient, g.core, g.site) for g in ep.pop.fields],
                      columns=["study", "patient", "core", "site"])
    sim = ep.pop.name == m7.LUNG
    if sim:
        specs = [("LUSC_vs_LUAD", df.site.eq("LUSC"), df.site.eq("LUAD"), (10, 10, 0))]
    else:
        haist = df.study.eq("Haist")
        _require((haist.sum(), df[haist].patient.nunique()) == (452, 66), "Haist cohort")
        benign = haist & df.site.eq("LN_benign")
        pt = haist & df.site.eq("PT")
        met = haist & df.site.eq("LN_met")
        specs = [("PT_vs_LN_benign", pt, benign, (33, 54, 22)),
                 ("LN_met_vs_LN_benign", met, benign, (35, 54, 32)),
                 ("PT+LN_met_vs_LN_benign+LN_met_adjacent", pt | met,
                  benign | (haist & df.site.eq("LN_met_adjacent")), None),
                 ("Schurch_front_vs_Orion_bulk", df.study.eq("Schurch"),
                  df.study.eq("Orion"), (25, 21, 0))]
    for name, a, b, expect in specs:
        A, B = (set(df.patient[mask]) for mask in (a, b))
        shared = A & B
        _require(not (a & b).any() and (len(A), len(B), len(shared)) ==
                 (expect or (len(A), len(B), 42)), "arm membership")
        if expect is None:
            _require((a | b).equals(haist), "unassigned Haist field")
        for paired in ([False, True] if shared else [False]):
            mask = (a | b) & df.patient.isin(shared if paired else A | B)
            ids = np.flatnonzero(mask)
            block = df.loc[mask].copy()
            block["A"] = a[mask]
            units = block.patient.to_numpy()
            starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
            _require(len(starts) == len(set(units)), "non-contiguous patient")
            weights, within, flat = np.zeros((3, len(block)))
            meta = dict(n_shared=len(shared), n_units=len(starts),
                        n_pt=np.nan if sim else len(starts), n_fields=len(ids),
                        unit="core" if sim else "patient",
                        scope=("descriptive_small_n_real_geometry_simulated_errors" if sim else
                               "cross_cohort_site_and_assay_confounded" if not shared else
                               "within_patient" if paired else "partially_overlapping_cohorts"))
            for sign, arm in [(1., "A"), (-1., "B")]:
                idx = block.A.eq(sign > 0).to_numpy()
                d = block[idx]
                n = d.patient.nunique()
                meta["n_"+arm], meta["cores_"+arm], meta["fields_"+arm] = n, d.core.nunique(), len(d)
                within[idx] = patient_weights(d)
                weights[idx] = sign*within[idx]/n
                flat[idx] = sign/(n*d.groupby("patient").core.transform("size").to_numpy())
                _require(abs(weights[idx].sum()-sign) < 1e-13, "non-unit arm mass")
                mass = np.add.reduceat(weights*idx, starts)
                _require(np.allclose(mass[mass != 0], sign/n, atol=1e-14, rtol=0), "patient mass")
            yield Comparison(name, "paired" if paired else "cohort", meta, ids, starts,
                             weights, within, flat)


def resample(A, B, present_a, present_b, tag, paired, sim):
    """Common randomizations across proxy columns. A/B rows are patient or core totals.

    Bootstrap the union of patients and re-normalize each arm. Independent arms
    use stratified resampling. Under exchangeability swap sides in pairs, and
    independently permute the singletons preserving their arm sizes. Permutation
    inference is conditional on these scores and membership patterns.
    """
    both = present_a & present_b
    only = ~both
    na, nb = int(present_a.sum()), int(present_b.sum())
    delta = A.sum(0)/na - B.sum(0)/nb
    rng = np.random.default_rng(seed(("m8boot", tag)))
    n = len(A)
    def counts(k, size):
        return rng.multinomial(k, np.full(k, 1/k), size=size)
    bootstrap = []
    for _ in range(10):
        if both.any():
            c = counts(n, 2000)
            ka, kb = c @ present_a, c @ present_b
            _require(min(ka.min(), kb.min()) > 0, "bootstrap missing arm")
            draw = (c @ A)/ka[:, None] - (c @ B)/kb[:, None]
        else:
            draw = counts(na, 2000) @ A[present_a]/na - counts(nb, 2000) @ B[present_b]/nb
        bootstrap.append(draw)
    lo, hi = np.quantile(np.vstack(bootstrap), [.025, .975], axis=0)
    if paired:
        _require(both.all(), "missing pair")
        p = np.array([stats.flip(v, ("m8flip", tag)) for v in (A-B).T])
        return lo, hi, p, "paired_sign_flip", 49999
    x = (A+B)[only]
    h = na-int(both.sum())
    start = ((A+B)[both].sum(0)*.5*(1/na-1/nb) - x.sum(0)/nb)
    diff = (A-B)[both]*.5*(1/na+1/nb)
    rng = np.random.default_rng(seed(("m8perm", tag)))
    count = np.zeros(len(delta), int)
    draws = math.comb(len(x), h) if sim else 49999
    if sim:
        combinations = itertools.combinations(range(len(x)), h)
    for first in range(0, draws, 2000):
        size = min(draws-first, 2000)
        if sim:
            idx = np.asarray(list(itertools.islice(combinations, size)))
        else:
            idx = np.argpartition(rng.random((size, len(x))), h-1, axis=1)[:, :h] if h else []
        selected = np.zeros((size, len(x)))
        if h:
            selected[np.arange(size)[:, None], idx] = 1.
        null = start + selected @ x * (1/na+1/nb)
        if len(diff):
            null += (2*rng.integers(2, size=(size, len(diff)), dtype=np.int8)-1) @ diff
        count += (np.abs(null) >= np.abs(delta)-1e-11).sum(0)
    p = count/draws if sim else (count+1)/(draws+1)
    method = "core_exact_permutation" if sim else (
        "paired_swap_and_singleton_permutation" if both.any() else "independent_patient_permutation")
    return lo, hi, p, method, draws


def signed_hull(weights, b):
    """Columns are outer lower, attained lower, attained upper, outer upper."""
    return np.einsum("i,ijk->jk", weights, np.where(weights[:, None, None] > 0, b, b[:, :, ::-1]))


def supervision(model, rule):
    if model == "morph_center":
        return "supervised_morph_control"
    return {"top_k": "oracle_field_count", "youden_z": "patient_OOF_trained",
            "half_count": "label_free"}.get(rule, "simulated_control")


def audit_comparison(ep, c, b, checks):
    sim = ep.pop.name == m7.LUNG
    a, idx, starts = c.weights, c.ids, c.starts
    bounds = b[idx]
    z = ep.values[idx]
    A, B = [np.add.reduceat(z*(c.within*arm)[:, None], starts, axis=0) for arm in (a > 0, a < 0)]
    pa, pb = [np.logical_or.reduceat(arm, starts) for arm in (a > 0, a < 0)]
    tag = (c.name, c.design, ep.graph, ep.estimand)
    lo, hi, p, test, nperm = resample(A, B, pa, pb, tag, c.design == "paired", sim)
    means_a, means_b = A[pa].mean(0), B[pb].mean(0)
    delta, flat = a @ z, c.flat @ z
    check(checks, "nested_estimate_"+str(tag), means_a-means_b-delta, n=len(delta))
    hull = signed_hull(a, bounds)
    by_arm = []
    for arm, present in ((a > 0, pa), (a < 0, pb)):
        per_pt = np.add.reduceat(bounds*(arm*c.within)[:, None, None], starts, axis=0)
        by_arm.append(per_pt[present])
    left, right = by_arm
    expected = ((left-right[:, :, ::-1]).mean(0) if c.design == "paired" else
                left.mean(0)-right.mean(0)[:, ::-1])
    check(checks, "signed_enclosure_"+str(tag), hull-expected, n=len(hull))
    for j, (model, rule, rep) in enumerate(ep.keys):
        k = j+1
        ld, lp, up, ud = hull[j]
        _require(ld-TOL <= delta[0] <= ud+TOL and lp <= delta[0]+TOL <= up+2*TOL, "truth")
        gaps = bounds[:, j, 1]-bounds[:, j, 0]+bounds[:, j, 3]-bounds[:, j, 2]
        status = m5.classify(ld, lp, up, ud)
        yield dict(contrast=c.name, design=c.design, **c.info, graph=ep.graph, estimand=ep.estimand,
                   model=model, rule=rule, replicate=rep,
                   supervision=supervision(model, rule),
                   score_validation="non_nested_oof" if model == "morph_center" else np.nan,
                   source={"vm_CD3":"VirTues-M2", "projected_T":"HistoPlexer",
                           "morph_center":"morphology_control", "actual_T":"measured_CD3_control"
                           }.get(model, "lung_simulation"),
                   theta_A_true=means_a[0], theta_B_true=means_b[0], delta_true=delta[0],
                   true_lo=lo[0], true_hi=hi[0], p_true=p[0],
                   theta_A_pred=means_a[k], theta_B_pred=means_b[k], delta_pred=delta[k],
                   pred_lo=lo[k], pred_hi=hi[k], p_pred=p[k], plugin_bias=delta[k]-delta[0],
                   sign_reversal=bool(delta[0]*delta[k] < 0 and min(abs(delta[k]), abs(delta[0])) > TOL),
                   patient_flat_true=flat[0], patient_flat_pred=flat[k],
                   n_boot=20000, test=test, n_permutations=nperm,
                   budget="observed_FP_FN_equalities" if rule == "top_k" else "observed_FP_FN_caps",
                   L_A=left[:, j, 0].mean(), U_A=left[:, j, 3].mean(),
                   L_B=right[:, j, 0].mean(), U_B=right[:, j, 3].mean(),
                   delta_min=ld, delta_max=ud, attained_low=lp, attained_high=up,
                   solver_gap=lp-ld+ud-up, n_fields_open=int((gaps > TOL).sum()),
                   sharp_endpoints=bool((gaps <= TOL).all()), stage1_status=status,
                   certified_sign=int(ld > TOL)-int(ud < -TOL),
                   veto_direction=bool(ld <= TOL and ud >= -TOL))


def stage_one(eps, bounds, checks):
    tighten(eps, checks)
    for ep, box in zip(eps, bounds, strict=True):
        if ep.pop.name == m7.LUNG:
            refine_lung(ep, box)
        tighten_field_bounds(ep, box, checks)
    rows = pd.DataFrame(row for ep, b in zip(eps, bounds, strict=True) for c in comparisons(ep)
                        for row in audit_comparison(ep, c, b, checks))
    # M2 convention: adjust comparisons inside each fixed endpoint/predictor.
    # The same seven true contrasts are tested only once per endpoint. Lung
    # is a single descriptive comparison per simulated realization.
    family = rows.groupby(["graph", "estimand", "model", "rule", "replicate"])
    rows["holm_m"] = family.p_true.transform("size")
    for kind in ("true", "pred"):
        rows[f"p_{kind}_holm"] = family["p_"+kind].transform(stats.holm)
    ref, proxy = (rows[f"p_{kind}_holm"] < .05 for kind in ("true", "pred"))
    # These are discordances with a reference test, not known population errors.
    rows["type_I_vs_reference"] = ~ref & proxy
    rows["type_II_vs_reference"] = ref & ~proxy
    rows["significant_opposite"] = ref & proxy & rows.sign_reversal
    _require(len(rows) == 7*3*12+120 and rows.groupby(
        ["graph", "estimand", "contrast", "design"]).p_true_holm.nunique().max() == 1, "Holm family")
    save(rows, "biological_contrasts")
    return rows


def reflect(a, values, bounds):
    """Put s=sign(a), w=|a|. Reflect y, x, b and both support endpoints.

    w*(sy-sb)=a*(y-b) and w²*(sx)*(sy)=a²*x*y. Thus forward beta is
    unchanged, even with both arms in a patient. Given earlier patients
    each error (I/p-1)*a*(y-b) is conditionally centered, with bracket
    (1-p)*a²*(y-b)²/p. Multiplying by I/p gives its unbiased estimate.
    Orthogonality within and across units adds these brackets exactly.

    At truth the M7 factor has expectation one since E[I/p]=1. For the
    two-point methods write h=t*w*(sy-sb)/p. The CGF uses the larger of
    log E exp((I-p)*h) at the two predictable endpoints by convexity.
    EB pays I*K(l)*h², where K(l) bounds the exact two-point penalty/h²
    on [l,u]. M9's predictable shift keeps l above log(1-p)/p. The
    pointwise version pays I*R(h) and has expectation one. All factors
    iterate by patient with a common slope per component. Two tails at
    40 control total noncoverage at .05, conditional on the fixed tissues.
    """
    s = np.sign(a)
    positive = np.where(s[:, None] > 0, bounds, -bounds[:, ::-1])
    return abs(a), s[:, None]*values, positive


def interval_stats(dest, name, ci, truth, proxy):
    lo, hi = ci
    _require(np.isfinite([lo, hi]).all(), "nonfinite interval")
    valid = lo <= hi
    right = valid & (lo > 0)
    left = valid & (hi < 0)
    measures = dict(coverage=(lo <= truth) & (hi >= truth), width=np.maximum(0., hi-lo),
                    empty=~valid, bias_detection=valid & ((lo > proxy) | (hi < proxy)),
                    sign_detection=right | left,
                    sign_recovery=(right & (truth > 0)) | (left & (truth < 0)),
                    wrong_sign=(right & (truth < 0)) | (left & (truth > 0)))
    for metric, val in measures.items():
        key = name+"_"+metric
        dest[key] = dest.get(key, 0.) + val.sum()


def node_reference(ep, idx, a, p):
    """Same expected verification cost. The pair identity is specific to D."""
    if ep.estimand == D:
        rho = (1-p)/p
        first, second = ep.var[idx, :, 0].T
        return dict(isolated_node_mse=(a*a) @ (rho*first + rho**2*second),
                    isolated_node_method="M7_pair_HT", node_all_observed_log10_mse=np.nan)
    # A separate, deliberately inefficient but unbiased comparator for nonlinear
    # contact: under independent nodes a complete field has probability p**n.
    keep = (p < 1) & (ep.y[idx] != 0.)
    t = -ep.pop.n[idx][keep]*np.log(p[keep])
    logv = 2*np.log(abs(a[keep]*ep.y[idx][keep])) + t + np.log(-np.expm1(-t))
    return dict(isolated_node_mse=np.nan, isolated_node_method=m7.NO_PAIRS,
                node_all_observed_log10_mse=logsumexp(logv)/np.log(10.))


def recover(ep, c, f, draws, chunk=512):
    from certify_then_recover import evalue_sharpening as m9

    idx, starts = c.ids, c.starts
    a, values, bounds = reflect(c.weights, ep.values[idx], ep.bounds[idx])
    _, _, tight = reflect(c.weights, ep.values[idx], ep.tight[idx])
    n = ep.pop.n[idx]
    p = m7.probabilities(a, n, ep.pop.study[idx], f)
    y = values[:, 0]
    truth = a @ y
    v = a*a*(1-p)/p
    ht = v @ (y*y)
    ref = node_reference(ep, idx, a, p)
    support = m7.population_bounds(a, p, y, bounds)
    reduced = m7.population_bounds(a, p, y, tight)
    sim = ep.pop.name == m7.LUNG
    targets = m7.SIM if sim else tuple(q[:2] for q in ep.keys)
    reps = m7.REPS if sim else 1
    _require(len(targets)*reps == len(ep.keys), "predictor indexing")
    sums = [dict() for _ in targets]
    tag = (c.name, c.design, f)
    roi = np.random.default_rng(seed(("m8roi", tag)))
    perm = np.random.default_rng(seed(("m8order", tag)))
    for rep, offset, size in m7.batches(draws*reps, reps, chunk=chunk):
        keep = roi.random((size, len(y))) < p
        order = perm.random((size, len(starts))).argsort(axis=1)
        cost = keep @ n
        zero = np.zeros_like(y)
        base = m7.e_terms(a, p, y, bounds, keep, np.zeros_like(keep, float), zero, m7.PRIMARY)
        ht_ci = m7.invert(base, support)
        ht_opt = m9.exact_eb_evalue_ci(y, a, p, tight, keep, method=m9.OPT)
        for j, acc in enumerate(sums):
            col = rep*len(targets)+j+1
            x = values[:, col]
            proxy = a @ x
            beta = m7.roi_beta(y, x, a, p, keep, starts, order)
            control = beta*x
            est, variance = m7.roi_estimate(y, a, p, keep, control)
            err = est-truth
            for name, val in dict(count=size, cost=cost.sum(), error=err.sum(), sse=err @ err,
                                  vhat=variance.sum(), bracket=((y-control)**2 @ v).sum(),
                                  beta=(beta @ a).sum()/a.sum(), proxy=proxy*size,
                                  raw_mse=(proxy-truth)**2*size,
                                  fixed_mse=(v @ (y-x)**2)*size).items():
                acc[name] = acc.get(name, 0.) + val
            half = m7.Z95*np.sqrt(variance)
            fit = m7.e_terms(a, p, y, bounds, keep, control, x, m7.PRIMARY)
            interval_stats(acc, "ht_e", ht_ci, truth, proxy)
            interval_stats(acc, "ht_eb_opt", ht_opt, truth, proxy)
            interval_stats(acc, "wald", (est-half, est+half), truth, proxy)
            interval_stats(acc, "e", m7.invert(m7.mixture(base, fit), support), truth, proxy)
            # Share M9's inversion, including single-tail rejection of all support.
            terms = m9._new_terms(y, a, p, tight, keep, control, (m9.CGF, m9.EB, m9.OPT))
            for key, label in ((m9.CGF, "cgf"), (m9.EB, "eb"), (m9.OPT, "eb_opt")):
                interval_stats(acc, label, m9._invert(terms[key], reduced), truth, proxy)
    rows = []
    for (model, rule), acc in zip(targets, sums, strict=True):
        num = acc.pop("count")
        _require(num == draws*reps, "draw count mismatch")
        s = {k:q/num for k, q in acc.items()}
        bias, mse, proxy = s.pop("error"), s.pop("sse"), s.pop("proxy")
        mcse = math.sqrt(max(0., mse-bias*bias)/(num-1))
        rows.append(dict(contrast=c.name, design=c.design, **c.info, graph=ep.graph,
                         estimand=ep.estimand, model=model, rule=rule, f=f,
                         method="adaptive_whole_ROI_GPPI", n_mc=num, n_predictors=reps,
                         draws_per_predictor=draws, cost_units=n.sum(), expected_cost=p @ n,
                         mean_cost=s.pop("cost"), n_certainty=(p == 1).sum(), min_p=p.min(),
                         delta_true=truth, delta_pred=proxy, plugin_bias=proxy-truth,
                         plugin_mse=s.pop("raw_mse"), gppi_mean=truth+bias, gppi_bias=bias,
                         mcse_bias=mcse, abs_bias_over_mcse=abs(bias)/mcse if mcse else np.nan,
                         gppi_mse=mse, mean_vhat=s.pop("vhat"), mean_bracket=s.pop("bracket"),
                         mean_beta=s.pop("beta"), ht_mse=ht, **ref, fixed_beta1_mse=s.pop("fixed_mse"),
                         node_over_gppi=m7.ratio(ref["isolated_node_mse"], mse),
                         ht_over_gppi=m7.ratio(ht, mse), support_width=np.diff(support).item(),
                         tightened_width=np.diff(reduced).item(), **s))
    return rows


def tighten(eps, checks):
    from certify_then_recover import evalue_sharpening as m9
    verification = []
    m9._tighten(eps, verification)
    for r in verification:
        check(checks, "M9_"+r["check"]+"_"+r.get("setting", eps[0].pop.name),
              r["max_error"], r["tolerance"], n=r["n"])


def crc_ht_checks(checks, recovery):
    """Keep paired HT references for the four CRC HistoPlexer comparisons."""
    crc = recovery[(recovery.contrast == "Schurch_front_vs_Orion_bulk") &
                   (recovery.graph == ANNULUS) & (recovery.model == "projected_T") &
                   recovery.rule.isin(("top_k", "youden_z")) & recovery.f.isin((.2, .3))]
    _require(len(crc) == 4 and not crc.duplicated(["rule", "f"]).any(), "CRC grid")
    for row in crc.to_dict("records"):
        stats = {k: v for k, v in row.items() if k.startswith("ht_eb_opt_")}
        _require(len(stats) == 7 and row["n_mc"] == N_REAL, "missing HT reference")
        counts = np.array([v*N_REAL for k, v in stats.items() if not k.endswith("_width")])
        check(checks, f"CRC_HT_E_eb_opt_{row['rule']}_{row['f']}", counts-counts.round(),
              1e-10, N_REAL)
        checks[-1].update(rule=row["rule"], f=row["f"], **stats)


def stage_two(eps, checks, workers=4):
    if not all(hasattr(ep, "tight") for ep in eps):
        tighten(eps, checks)
    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(recover, ep, c, f, N_SIM if ep.pop.name == m7.LUNG else N_REAL)
                for ep in eps for c in comparisons(ep) for f in m7.BUDGETS]
        for i, future in enumerate(jobs, 1):
            rows.extend(future.result())
            if i % 3 == 0:
                print(f"Recovery {i}/{len(jobs)} jobs {time.monotonic()-start:.1f}s", flush=True)
    _require(len(rows) == 768, "incomplete recovery")
    crc_ht_checks(checks, pd.DataFrame(rows))
    save(rows, "contrast_recovery")
    return pd.DataFrame(rows)


REGION_MODELS = {"vm":"VirTues-M2", "hp":"HistoPlexer", "hipi":"HIPI"}
AXES = (("CD3_vs_CD20", "CD3", "CD20", ("vm", "hp", "hipi")),
        ("CK_vs_CD3", "CK", "CD3", ("vm",)))
REGION_GRAPH = "512px_crop_grid_full_shared_side"
GRID_MIN = 8


def region_tables(checks):
    """R37 fields.py stores upper-left x,y in source pixels. paired_markers.py
    exports x*mpp,y*mpp in regions128. Only these coordinates, not the
    larger native readouts, are joined to the four matched quadrants.
    """
    d, v, h, w = [pd.read_csv(R37_RESULTS / (name+".csv.gz"), float_precision="round_trip")
                  for name in ("regions", "virtual_regions", "hipi_regions", "regions128")]
    key = ["study", "window"]
    full = key+["quad"]
    _require((len(d), len(v), len(h), len(w)) == (20720, 15560, 15560, 3890), "R37 counts")
    matched = d.merge(v, on=full, validate="1:1").merge(h, on=full, validate="1:1")
    ids = key+["pid", "specimen", "site"]
    d = matched.merge(w[ids+["x_um", "y_um", "side_um"]], on=ids, validate="m:1")
    d = d.sort_values(["study", "pid", "specimen", "window", "quad"]).reset_index(drop=True)
    _require(len(d) == len(v) and d.reg.all() and (d.coverage >= .99).all()
             and d.groupby(key).size().eq(4).all() and d.groupby(key).ngroups == len(w)
             and np.all(d.quad.values.reshape(-1, 4) == np.arange(4))
             and d.groupby(["study", "pid"]).split.nunique().max() == 1
             and d.groupby(["study", "specimen"]).pid.nunique().max() == 1
             and d.groupby(key).split.nunique().max() == 1, "registration or fold mismatch")
    mpp = np.where(d.study.eq("Orion"), .325, .37744)
    # measure.windows and hipi.geometry both use q=2*row+col and
    # n=149 (Orion) or 128. The central 2n x 2n square is NOT 512px.
    n = np.where(d.study.eq("Orion"), 149, 128)
    check(checks, "R37_quadrant_um", d.square_um-n*mpp, n=len(d))
    check(checks, "R37_native_um", d.side_um-2*np.rint(64/mpp)*mpp, n=len(d))
    xy = d[["x_um", "y_um"]].to_numpy()/mpp[:, None]
    check(checks, "R37_source_integer_pixel_coordinates", xy-xy.round(), 1e-8, len(d))
    d[["x", "y"]] = xy.round().astype(int)
    _require((d.singleT+d.singleB <= d.ok).all(), "inconsistent cell counts")
    return d


def rank_comparison(frame, pos, neg):
    """R37 mid-ECDF convention, learned independently by marker off fold.
    Freeze other-fold measured values for the target and each model's own
    other-fold predictions for its score. No refitting on sampled ROIs.
    A positive call denotes strictly greater relative enrichment. Equal
    percentiles count as no positive enrichment and are also tabulated.
    """
    x = frame[[pos, neg]].to_numpy()
    _require(np.isfinite(x).all(), "missing marker measurement")
    folds = frame.split.to_numpy()
    score = np.zeros(len(x))
    for f in np.unique(folds):
        test = folds == f
        for j, s in enumerate((1., -1.)):
            ref = np.sort(x[~test, j])
            score[test] += s*(ref.searchsorted(x[test, j], "left") +
                              ref.searchsorted(x[test, j], "right"))/(2.*len(ref))
    return score


def concordance(y, z, u, v):
    """Autocorrelation is Pearson on both orientations of the actual edges."""
    fp, fn = m5.errors(z, y)
    e = (z != y).astype(float)
    n = len(e)
    rate = (e[u].mean()+e[v].mean())/2
    joint = (e[u]*e[v]).mean()
    corr = (joint-rate**2)/(rate*(1-rate)) if 0 < rate < 1 else np.nan
    return dict(n_labels=n, n_edges=len(u), fp=fp, fn=fn, correct=n-fp-fn,
                error_rate=(fp+fn)/n, positive_true=y.mean(), positive_pred=z.mean(),
                prevalence_bias=z.mean()-y.mean(), sensitivity=1-fn/y.sum() if y.sum() else np.nan,
                specificity=1-fp/(n-y.sum()) if y.sum() < n else np.nan,
                edge_error_rate=rate, adjacent_both_error=joint, error_autocorr=corr)


def quadrants(study, d):
    nwin = len(d)//4
    edges = 4*np.arange(nwin)[:, None, None]+np.array([[0, 1], [0, 2], [1, 3], [2, 3]])
    u, v = edges.reshape(-1, 2).T
    wt = patient_weights(d, "pid", "specimen")/d.pid.nunique()
    for axis, pos, neg, models in AXES:
        target = rank_comparison(d, pos, neg)
        y = (target > 0).astype(np.int8)
        first, second = ("singleT", "singleB") if pos == "CD3" else ("epi", "T")
        for name in models:
            score = rank_comparison(d, name+"_"+pos, name+"_"+neg)
            z = (score > 0).astype(np.int8)
            # Cells have no individual three-model calls in R37. This is the
            # disagreement of counts with the label assigned to their quadrant.
            hits = d[first].to_numpy()+d[second].to_numpy()
            wrong = np.where(z, d[second], d[first]).sum()
            e = (z != y)
            k = e.reshape(nwin, 4).sum(1)
            yield dict(section="quadrant_concordance", study=study, marker_axis=axis,
                       model=REGION_MODELS[name], rule="OOF_mid_ECDF_strict_positive",
                       n_pt=d.pid.nunique(), n_specimens=d.specimen.nunique(), n_windows=nwin,
                       n_quadrants=len(d), n_strict=int(d.strict.sum()), side_um=d.square_um.iloc[0],
                       reference_ties=(target == 0).sum(), prediction_ties=(score == 0).sum(),
                       patient_equal_error=wt @ e,
                       rank_correlation=pd.Series(score).corr(pd.Series(target), method="spearman"),
                       within_window_permuted_joint_error=(k*(k-1)).mean()/12,
                       count_basis=first+"+"+second, marker_count=hits.sum(),
                       count_disagreement=wrong, count_disagreement_rate=wrong/hits.sum(),
                       graph="within_window_4_shared_sides",
                       scope="quadrant_call_vs_marker_counts_not_per_cell_inference",
                       **concordance(y, z, u, v))


def crop_components(study, d):
    """Exclude diagonal, partial and gap neighbors. Never bridge specimens."""
    components = []
    size, shared, partial = [], 0, 0
    for _, frame in d.groupby("specimen", sort=False):
        xy = frame[["x", "y"]].to_numpy()
        dist = np.sort(abs(xy[:, None, :]-xy), axis=2)
        i, j = np.triu_indices(len(xy), 1)
        _require(np.all(dist[i, j, 1] >= 512), "overlapping source crops")
        adj = (dist[:, :, 1] == 512) & (dist[:, :, 0] == 0)
        shared += int(adj[i, j].sum())
        partial += int(((dist[i, j, 1] == 512) & (dist[i, j, 0] > 0)
                        & (dist[i, j, 0] < 512)).sum())
        n, lab = connected_components(adj, directed=False)
        for k in range(n):
            ids = frame.index[lab == k].to_numpy()
            size.append(len(ids))
            if len(ids) >= GRID_MIN:
                components.append(ids)
    kept = d.loc[np.concatenate(components)] if components else d.iloc[:0]
    mpp = .325 if study == "Orion" else .37744
    geometry = dict(section="geometry", graph=REGION_GRAPH, study=study, n_pt=d.pid.nunique(),
                    n_specimens=d.specimen.nunique(), n_windows=len(d), n_quadrants=4*len(d),
                    n_edges=shared, excluded_partial_sides=partial, n_components=len(size),
                    max_component=max(size), n_eligible_components=len(components),
                    eligible_windows=len(kept), eligible_specimens=kept.specimen.nunique(),
                    eligible_patients=kept.pid.nunique(), grid_step_um=512*mpp,
                    measured_square_um=2*d.square_um.iloc[0],
                    central_gap_um=512*mpp-2*d.square_um.iloc[0],
                    scope="crop_grid_proximity_not_marker_patch_contact" if components else
                    "no_full_side_component_with_at_least_8_windows")
    return geometry, components


def tile_graph(frame, k, truth):
    """One connected component is one whole verification ROI."""
    first = frame.iloc[0]
    xy = frame[["x", "y"]].to_numpy()
    diff = abs(xy[:, None, :]-xy)
    mask = (diff.max(2) == 512) & (diff.min(2) == 0)
    _require(first.study == "Orion" and len(frame) >= GRID_MIN and
             connected_components(mask, directed=False)[0] == 1, "bad crop component")
    xy = (xy+256)*.325
    distance = cdist(xy, xy)
    _require(np.array_equal(np.isclose(distance, 166.4, atol=1e-8, rtol=0), mask),
             "source and physical grid mismatch")
    n = len(frame)
    g = ident.FieldGraph(first.study, first.pid, first.specimen, f"{first.specimen}_{k}",
                         first.site, False, False, n, 0, None, None, None, None, [], [],
                         truth, np.arange(n, dtype=np.uint64), {}, xy, np.arange(n))
    return m5._rewire(g, distance, mask)


def grid_extrema(g, z, fp, fn):
    """Exact cut DP. A partial labeling needs only its FP/FN counts and
    the labels of vertices still adjacent to an unprocessed vertex.
    Charge each edge at its later endpoint. At each state retain the
    minimum and maximum cut counts. FP,FN fix k and hence H_mix.
    """
    neighbors = [sum(1 << int(j) for j in js) for js in g.adj]
    def sweep(order):
        past = 0
        for i in map(int, order):
            past |= 1 << i
            live = sum(1 << j for j, nb in enumerate(neighbors)
                       if (past >> j) & 1 and nb & ~past)
            yield i, live
    paths = [list(sweep(np.lexsort((g.xy[:, j], g.xy[:, 1-j])))) for j in (0, 1)]
    order = min(paths, key=lambda path:max(mask.bit_count() for _, mask in path))
    blank = np.full((2, fp+1, fn+1), 1_000_000, np.int32)
    tables = {0:blank.copy()}
    tables[0][:, 0, 0] = 0
    past = 0
    for i, live in order:
        earlier = neighbors[i] & past
        new = {}
        for mask, table in tables.items():
            for value in (0, 1):
                di, dj = int(z[i] > value), int(z[i] < value)
                if di > fp or dj > fn:
                    continue
                key = (mask | (value << i)) & live
                if key not in new:
                    new[key] = blank.copy()
                inc = (earlier & (~mask if value else mask)).bit_count()
                dest = new[key][:, di:, dj:]
                src = table[:, :fp+1-di, :fn+1-dj]
                np.minimum(dest[0], src[0]+inc, out=dest[0])
                np.minimum(dest[1], src[1]-inc, out=dest[1])
        tables = new
        past |= 1 << i
    _require(set(tables) == {0}, "frontier not exhausted")
    k = int(z.sum())-np.arange(fp+1)[:, None]+np.arange(fn+1)
    lo, minus_hi = tables[0]/g.m
    return np.array([(lo-g.hmix_table[k]).min(), (-minus_hi-g.hmix_table[k]).max()])


def grid_bounds(ep, checks):
    b = np.empty((len(ep.y), len(ep.keys), 4))
    errs, small, gaps = [], [], []
    for i, (g, labels) in enumerate(zip(ep.pop.fields, ep.labels)):
        if g.n <= 14:
            y = ((np.arange(1 << g.n)[:, None] >> np.arange(g.n)) & 1).astype(np.int8)
            mix = (y[:, g.edges_u] != y[:, g.edges_v]).mean(1)-g.hmix_table[y.sum(1)]
        for j, z in enumerate(labels[:, 1:].T):
            fp, fn = m5.errors(z, g.y_true)
            milp = solve_one(g, z, False, False, .35, force_milp=True)
            lo, hi = grid_extrema(g, z, fp, fn)
            b[i, j] = lo, lo, hi, hi
            ld, lp, up, ud = milp
            errs.append(max(0., ld-lo, lo-lp, up-hi, hi-ud))
            gaps.append(lp-ld+ud-up)
            if g.n <= 14:
                valid = ((y < z).sum(1) <= fp) & ((y > z).sum(1) <= fn)
                small.extend((mix[valid].min()-lo, mix[valid].max()-hi))
    check(checks, ep.pop.name+"_DP_vs_MILP_enclosure", errs, TOL, len(errs))
    check(checks, ep.pop.name+"_DP_vs_2^n", small, 9.99e-16, len(small)//2)
    return validated(ep, b, checks), np.array(gaps).reshape(b.shape[:2])


def region_endpoint(axis, pos, neg, models, tiles, components, checks):
    truth = rank_comparison(tiles, pos, neg)
    pred = [rank_comparison(tiles, name+"_"+pos, name+"_"+neg) for name in models]
    labels = (np.column_stack([truth]+pred) > 0).astype(np.int8)
    fields = [tile_graph(tiles.loc[ids], k, labels[ids, 0]) for k, ids in enumerate(components)]
    keys = tuple((REGION_MODELS[name], "OOF_mid_ECDF_strict_positive", 0) for name in models)
    pop = m7.population("Orion_"+axis, fields)
    _require((len(pop.starts), len(fields), pop.n.sum(), sum(g.m for g in fields)) ==
             (23, 83, 1164, 1541), "crop graph denominator")
    return m7.endpoint(checks, pop, REGION_GRAPH, D, keys, [labels[ids] for ids in components])


def evaluate_regions(ep, axis, checks):
    b, gaps = grid_bounds(ep, checks)
    pop = ep.pop
    a = pop.a
    box = signed_hull(a, b)
    offsets = np.r_[0, pop.n.cumsum()[:-1]]
    u, v = [np.concatenate([getattr(g, side)+offset for g, offset in zip(pop.fields, offsets)])
            for side in ("edges_u", "edges_v")]
    z = np.vstack(ep.labels)
    meta = dict(n_pt=len(pop.starts), n_units=len(pop.starts), unit="patient",
                n_specimens=len({g.core for g in pop.fields}), n_fields=len(pop.fields),
                scope="Orion_central_marker_enrichment_on_crop_grid")
    c = Comparison(axis, "cohort_mean", meta, np.arange(len(a)), pop.starts, a, None, None)
    tighten([ep], checks)
    rows = []
    for f in m7.BUDGETS:
        for j, row in enumerate(recover(ep, c, f, N_REAL)):
            ld, lp, up, ud = box[j]
            status = m5.classify(ld, lp, up, ud)
            d = ep.values[:, j+1]
            fields = np.add.reduceat((a*len(pop.starts))[:, None]*b[:, j, :], pop.starts, axis=0)
            pt_cert = (fields[:, 0] > TOL) | (fields[:, 3] < -TOL)
            row.update(section="spatial_validation", marker_axis=axis, study="Orion",
                       cost_unit="matched_window", sampling_unit="whole_connected_component",
                       budget="observed_FP_FN_caps", n_windows=pop.n.sum(), n_quadrants=4*pop.n.sum(),
                       stage1_min=ld, stage1_max=ud, stage1_status=status, sharp_endpoints=True,
                       milp_open_before_DP=int((gaps[:, j] > TOL).sum()),
                       n_certified_patients=pt_cert.sum(),
                       n_certified_components=((b[:, j, 0] > TOL) | (b[:, j, 3] < -TOL)).sum(),
                       n_degenerate_true=sum(len(np.unique(g.y_true)) == 1 for g in pop.fields),
                       n_degenerate_pred=sum(len(np.unique(q[:, j+1])) == 1 for q in ep.labels),
                       sign_reversal=(a @ ep.y)*(a @ d) < 0,
                       **concordance(z[:, 0], z[:, j+1], u, v))
            for item in ("true", "pred"):
                row["theta_"+item] = row.pop("delta_"+item)
            rows.append(row)
    return rows


def region_metadata(frame):
    """Describe the retained Orion grid separately from all R37 quadrants."""
    orion = frame.study.eq("Orion")
    spatial = orion & frame.section.eq("spatial_validation")
    geometry = frame.loc[orion & frame.section.eq("geometry")].iloc[0]
    for key in ("grid_step_um", "measured_square_um", "central_gap_um"):
        frame.loc[spatial, key] = geometry[key]
    frame.loc[spatial, "scope"] = "regional_enrichment_not_cell_cell_contact"
    frame.loc[spatial, "n_patients_also_in_R38"] = 16
    scored = frame.section.isin(("spatial_validation", "quadrant_concordance"))
    frame.loc[scored, "ecdf_reference"] = "frozen_other_fold_measured_target_and_model_specific_scores"
    ck = orion & scored & frame.marker_axis.eq("CK_vs_CD3") & frame.model.eq("VirTues-M2")
    frame.loc[ck, "CK_query"] = "KRT8 (P05787)"
    frame.loc[ck, "CK_reference"] = "Pan-CK"


def regions(checks):
    data = region_tables(checks)
    rows = []
    for study, d in data.groupby("study", sort=True):
        # Equal-area quadrants give one central measurement square (Orion 96.85 µm)
        # per original crop. Use no 128 um marker reads and no unregistered fields.
        tiles = d.groupby(["pid", "specimen", "window"], sort=False, as_index=False).agg(
            dict(study="first", site="first", split="first", x="first", y="first", square_um="first",
                 **{k:"mean" for k in d.columns if k.split("_")[-1] in ("CD3", "CD20", "CK")}))
        meta, components = crop_components(study, tiles)
        rows.append(meta)
        rows.extend(quadrants(study, d))
        if not components:
            continue
        for axis, pos, neg, models in AXES:
            ep = region_endpoint(axis, pos, neg, models, tiles, components, checks)
            rows.extend(evaluate_regions(ep, axis, checks))
            print(study, axis, "spatial validation complete", flush=True)
        for model in ("HistoPlexer", "HIPI"):
            rows.append(dict(section="unavailable_axis", study=study, marker_axis="CK_vs_CD3",
                             model=model, scope="no_matched_CK_prediction_in_R37_exports"))
    frame = pd.DataFrame(rows)
    region_metadata(frame)
    _require(len(frame[frame.section == "spatial_validation"]) == 12, "region settings missing")
    save(frame, "multimodel_regions")
    return frame


def verify_signed(checks):
    """All inclusion patterns, all six patient orders, both signs, unequal
    probabilities and a separate certainty-field case. Exact expectations
    for unit-mean bets, positive excess over one for supermartingales.
    """
    from certify_then_recover import evalue_sharpening as m9

    starts = np.array([0, 2, 4])
    units = np.repeat(np.arange(3), 2)
    X = np.array([2, -4, -2, 3, 1, -1])/32
    Y = np.array([3, -1, 2, 1, 2, -2])/32
    B = np.array([[-6, 11], [-5, 9], [-8, 6], [-6, 7], [-5, 8], [-8, 6]])/16
    for paired in (True, False):
        tag = "paired" if paired else "overlap_and_certainty"
        weight = (np.array([1., -1.]*3)/3 if paired else
                  np.array([.25, .25, .5, -.5, -.25, -.25]))
        p = np.array([2., 3., 4., 5., 6., 3. if paired else 8.])/8
        a, yx, bounds = reflect(weight, np.column_stack([Y, X]), B)
        y, x = yx.T
        theta = weight @ Y
        support = m7.population_bounds(a, p, y, bounds)
        masks, mass = m7.states(p[p < 1])
        keep = np.ones((len(masks), len(p)), bool)
        keep[:, p < 1] = masks
        corners = np.where(masks, B[p < 1, 1], B[p < 1, 0]) @ weight[p < 1] + weight[p == 1] @ Y[p == 1]
        worst = {}
        def test(key, error):
            worst[key] = max(worst.get(key, 0.), float(np.abs(error).max()))
        test("signed_support", support-np.array([corners.min(), corners.max()]))
        test("probability_mass", mass.sum()-1.)
        v = weight**2*(1-p)/p
        for perm in itertools.permutations(range(3)):
            order = np.tile(perm, (len(keep), 1))
            beta = m7.roi_beta(y, x, a, p, keep, starts, order)
            for j, unit in enumerate(perm):
                seen = np.isin(units, perm[:j])
                design = keep[:, seen]*(v[seen]/p[seen])
                target = (design @ (X[seen]*Y[seen]))/(
                    max((v*X**2).max(), 1e-12)+design @ (X[seen]**2))
                test("patient_predictability", beta[:, units == unit]-np.clip(target, 0, 1)[:, None])
            for name, coef in (("HT", np.zeros_like(beta)), ("fixed", np.ones_like(beta)),
                               ("adaptive", beta)):
                est, variance = m7.roi_estimate(y, a, p, keep, coef*x)
                resid = Y-coef*X
                direct = theta+((keep/p-1)*resid) @ weight
                test(name+"_signed_identity", est-direct)
                test(name+"_unbiased", math.fsum(mass*est)-theta)
                test(name+"_Vhat_unbiased", math.fsum(mass*((est-theta)**2-variance)))
                test(name+"_bracket", math.fsum(mass*((est-theta)**2-resid**2 @ v)))
            zero = m7.e_terms(a, p, y, bounds, keep, np.zeros_like(beta), 0*x, m7.PRIMARY)
            fit = m7.e_terms(a, p, y, bounds, keep, beta*x, x, m7.PRIMARY)
            mix = m7.mixture(zero, fit)
            methods = {"E_zero":zero, "E_control":fit, "E_mix":mix}
            newer = m9._new_terms(y, a, p, bounds, keep, beta*x, (m9.CGF, m9.EB, m9.OPT))
            methods.update(newer)
            for name, terms in methods.items():
                for side in terms:
                    t, logs = side[:2]
                    prior = side[2] if len(side) == 3 else np.full(len(t), 1/len(t))
                    means = np.array([math.fsum(mass*np.exp(line-slope*theta))
                                      for slope, line in zip(t, logs)])
                    error = np.r_[means-1, prior @ means-1]
                    if name in (m9.CGF, m9.EB):
                        test(name+"_supermean_excess", np.maximum(0., error))
                    else:
                        test(name+"_mean_one", error)
                lo, hi = (m9._invert(terms, support) if name in newer else m7.invert(terms, support))
                test(name+"_noncoverage_excess", max(0., mass[(lo > theta) | (hi < theta)].sum()-.05))
            # Unobservable exact CGF at truth for verification only. Production
            # replaces it by the predictable maximum over interval endpoints.
            active = p < 1
            q = p[active]
            for t, _, _ in newer[m9.CGF]:
                for slope in t:
                    h = slope*weight[active]*(Y[active]-beta[:, active]*X[active])/q
                    logcgf = np.log((1-q)*np.exp(-q*h)+q*np.exp((1-q)*h))
                    exact = np.exp(((keep[:, active]-q)*h-logcgf).sum(1))
                    test("exact_two_point_CGF_identity", math.fsum(mass*exact)-1.)
        for name, error in worst.items():
            check(checks, "2^n_"+tag+"_"+name, error, 9.999e-16,
                  n=len(keep)*(1 if name in ("signed_support", "probability_mass") else 6))


def verify_field_math(checks, eps):
    """Audit both solvers independently of the saved synthetic tables."""
    for ep in eps[:3]:
        name = ep.graph+"_"+ep.estimand
        contact = ep.estimand == CONTACT
        errors, inner = [], []
        for i in [next(j for j, g in enumerate(ep.pop.fields) if g.n == n) for n in (7, 9, 11)]:
            g = ep.pop.fields[i]
            states = m7.states(np.full(g.n, .5))[0].astype(np.int8)
            if contact:
                vals = np.array([m5.delta_ftb(g, lab) for lab in states])
            else:
                vals = np.array([m5.mixing(g, lab)["D"] for lab in states])
            for j, (_, rule, _) in enumerate(ep.keys):
                z = ep.labels[i][:, j+1]
                fp, fn = m5.errors(z, g.y_true)
                a, b = (states < z).sum(1), (states > z).sum(1)
                exact = rule == "top_k"
                mask = ((a == fp) & (b == fn)) if exact else ((a <= fp) & (b <= fn))
                ref = np.repeat([vals[mask].min(), vals[mask].max()], 2)
                errors.append(solve_one(g, z, contact, exact, 2.)-ref)
                inner.append(solve_one(g, z, contact, exact, 2., force_milp=True)-ref)
        check(checks, "2^n_FP_FN_"+name, errors, 9.999e-16, len(errors))
        check(checks, "MILP_vs_2^n_"+name, inner, 1e-8, len(inner))
    ep = eps[2]
    i = next(i for i, g in enumerate(ep.pop.fields) if g.field == "46f40aa2c186")
    g = ep.pop.fields[i]
    z = ep.labels[i][:, 1+ep.keys.index(("morph_center", "top_k", 0))]
    lab, _ = m6._enumerate(g, z, np.flatnonzero(z), np.flatnonzero(1-z), 2, 2, True, 4, 8192)
    values = [m5.delta_ftb(g, row) for row in lab]
    reference = np.repeat([min(values), max(values)], 2)
    check(checks, "mSIGHT_restricted_states_46f40aa2c186", solve_one(g, z, True, True, 1.)-reference,
          9.999e-16, len(values))
    check(checks, "mSIGHT_uncut_46f40aa2c186", uncut_contact(g, z, 2, 2, True, 1.)-reference,
          TOL, len(values))


def lung_milp(args):
    """Eliminate forced labels in the same L0 problem using M6's formulation."""
    g, z = args
    fp, fn = m5.errors(z, g.y_true)
    for seconds in (1., 8.):
        r = m6.solve_bounds_fixed(g, z, fp, fn, force_milp=True, time_limit=seconds)
        if r.L_primal-r.L_dual+r.U_dual-r.U_primal <= TOL:
            break
    return r.L_dual, r.L_primal, r.U_primal, r.U_dual


def refine_lung(ep, box):
    gap = box[:, :, 1]-box[:, :, 0]+box[:, :, 3]-box[:, :, 2]
    idx = list(zip(*np.where(gap > TOL)))
    print("Lung unresolved before reduced MILP", len(idx), flush=True)
    if idx:
        tasks = [(ep.pop.fields[i], ep.labels[i][:, j+1]) for i, j in idx]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for (i, j), row in zip(idx, pool.map(lung_milp, tasks)):
                lo, lp, up, hi = box[i, j]
                box[i, j] = max(lo, row[0]), min(lp, row[1]), max(up, row[2]), min(hi, row[3])


def tighten_field_bounds(ep, box, checks):
    """Intersect dual enclosures with certified graph support and a discrete
    relaxation. For a fixed k, H is an integer cut divided by m, and F an
    integer divided by k. Keep every lattice point within 1e-8 of the dual.
    No assertion of a sharp endpoint follows from crossing zero alone.
    """
    for i, g in enumerate(ep.pop.fields):
        contact = ep.estimand == CONTACT
        null = m5._nulls(g) if contact else g.hmix_table
        deg = np.sort(g.degree)
        cap = np.r_[0, np.cumsum(deg[::-1])]
        low, high = ep.tight[i]
        for j, (_, rule, _) in enumerate(ep.keys):
            ld, lp, up, ud = box[i, j]
            if lp-ld+ud-up <= TOL and ep.estimand == D:
                # D is on the 1/lcm(m,N) lattice, even at variable k.
                step = 1/math.lcm(g.m, g.n*(g.n-1)//2)
                if max(lp-ld, ud-up)+TOL < step:
                    box[i, j] = lp, lp, up, up
                    continue
            z = ep.labels[i][:, j+1]
            fp, fn = m5.errors(z, g.y_true)
            kh = int(z.sum())
            k = np.array([kh-fp+fn]) if rule == "top_k" else np.arange(kh-fp, kh+fn+1)
            if contact:
                denom = np.maximum(1, k)
                floor = np.maximum(0, k-np.searchsorted(deg, k))
                ceiling = np.minimum(np.minimum(k, cap[g.n-k]), np.count_nonzero(deg))
            else:
                denom = g.m
                floor = 0
                ceiling = np.minimum(np.minimum(cap[k], cap[g.n-k]), g.m)
            mins = np.maximum(floor, np.ceil((max(ld, low)+null[k]-TOL)*denom))
            maxs = np.minimum(ceiling, np.floor((min(ud, high)+null[k]+TOL)*denom))
            valid = mins <= maxs
            _require(valid.any(), "empty relaxation")
            ld = max(ld, low, ((mins/denom)-null[k])[valid].min())
            ud = min(ud, high, ((maxs/denom)-null[k])[valid].max())
            _require(ld <= lp+TOL and ud+TOL >= up, "lattice excludes witness")
            box[i, j] = min(ld, lp), lp, up, max(ud, up)
    check(checks, f"discrete_enclosures_{ep.pop.name}_{ep.graph}_{ep.estimand}",
          max(0., -np.diff(box, axis=2).min(), (box[:, :, 0]-ep.y[:, None]).max(),
              (ep.y[:, None]-box[:, :, 3]).max()), TOL, len(ep.y)*len(ep.keys))


def verify_joint_enumeration(checks, eps):
    """Compare joint A/B label enumeration with signed interval arithmetic
    and verify the signed independent-node benchmark on real small graphs.
    """
    for ep in eps[:3]:
        ids = [i for i, g in enumerate(ep.pop.fields) if g.n <= 6][:2]
        _require(len(ids) == 2, "need two test fields")
        ga, gb = [ep.pop.fields[i] for i in ids]
        p = np.array([.5, .75])
        all_bits, mass = m7.states(np.repeat(p, [ga.n, gb.n]))
        parts = np.split(all_bits.astype(np.int8), [ga.n], axis=1)
        obs, stats_by_arm = [], []
        for g, prob, bit in zip([ga, gb], p, parts):
            if ep.estimand == D:
                obs.append(m7.node_ht(g, g.y_true[:, None], bit.astype(bool), prob)[:, 0])
                val = (bit[:, g.edges_u] != bit[:, g.edges_v]).mean(1)-g.hmix_table[bit.sum(1)]
            else:
                val = np.array([m5.delta_ftb(g, b) for b in bit])
            stats_by_arm.append(val)
        if ep.estimand == D:
            err = obs[0]-obs[1]-(ep.y[ids[0]]-ep.y[ids[1]])
            ref = node_reference(ep, np.array(ids), np.ones(2), p)
            check(checks, "2^n_signed_node_HT_"+ep.graph,
                  [math.fsum(mass*err), math.fsum(mass*err**2)-ref["isolated_node_mse"]],
                  9.999e-16, len(mass))
        discrepancies = []
        for j, (_, rule, _) in enumerate(ep.keys):
            valid = np.ones(len(mass), bool)
            boxes = []
            for i, g, bit in zip(ids, (ga, gb), parts):
                z = ep.labels[i][:, j+1]
                fp, fn = m5.errors(z, g.y_true)
                a, b = (bit < z).sum(1), (bit > z).sum(1)
                exact = rule == "top_k"
                valid &= ((a == fp) & (b == fn)) if exact else ((a <= fp) & (b <= fn))
                boxes.append(solve_one(g, z, ep.estimand == CONTACT, exact, 2.))
            result = signed_hull(np.array([1., -1.]), np.array(boxes)[:, None, :])[0]
            target = (stats_by_arm[0]-stats_by_arm[1])[valid]
            discrepancies.append(result-np.repeat([target.min(), target.max()], 2))
        check(checks, "2^n_joint_contrast_"+ep.graph+"_"+ep.estimand,
              discrepancies, 9.999e-16, len(mass)*len(ep.keys))


def verify_outputs(checks):
    """Read back the actual deliverables and cross-check their denominators."""
    bio, rec, reg = [pd.read_csv(RESULTS/f"m8_{name}.csv", float_precision="round_trip")
                     for name in ("biological_contrasts", "contrast_recovery", "multimodel_regions")]
    keys = ["contrast", "design", "graph", "estimand", "model", "rule"]
    _require(len(bio) == 372 and len(rec) == 768 and len(reg) == 29 and
             not bio.duplicated(keys+["replicate"]).any() and not rec.duplicated(keys+["f"]).any()
             and rec.groupby(keys).size().eq(3).all(), "coverage of requested grid")
    ordered = bio[["delta_min", "attained_low", "delta_true", "attained_high", "delta_max"]]
    check(checks, "contrast_enclosures_readback", max(0., -np.diff(ordered, axis=1).min()), TOL, len(bio))
    check(checks, "A_minus_B_readback", [bio.L_A-bio.U_B-bio.delta_min, bio.U_A-bio.L_B-bio.delta_max,
          bio.theta_A_true-bio.theta_B_true-bio.delta_true, bio.theta_A_pred-bio.theta_B_pred-bio.delta_pred],
          1e-12, len(bio))
    _require(((bio.stage1_status != "strict_opposite_ni") |
             ((bio.attained_low < -TOL) & (bio.attained_high > TOL))).all(), "missing opposite witnesses")
    counts = bio.groupby(keys)[["delta_true", "delta_pred", "plugin_bias"]].mean()
    merged = rec.join(counts, on=keys, rsuffix="_stage1", validate="m:1")
    check(checks, "consistent_stages", [merged[k]-merged[k+"_stage1"] for k in counts],
          1e-12, len(rec))
    crc = bio[(bio.contrast == "Schurch_front_vs_Orion_bulk") & (bio.graph == ANNULUS)
              & (bio.model == "projected_T") & (bio.rule == "top_k")].iloc[0]
    check(checks, "CRC_sensitivity_flat_patient", [crc.patient_flat_true-.07400942550567148,
          crc.patient_flat_pred+.039826757571940846], 1e-12, 2)
    _require(bio.holm_m.eq(np.where(bio.unit.eq("patient"), 7, 1)).all(), "Holm family sizes")
    for target in ("true", "pred"):
        discrepancies = []
        for _, group in bio.groupby(["graph", "estimand", "model", "rule", "replicate"]):
            ordered_p = group.sort_values("p_"+target)
            adjusted = 0.
            for i, (p, actual) in enumerate(ordered_p[["p_"+target, "p_"+target+"_holm"]].to_numpy()):
                adjusted = min(1., max(adjusted, p*(len(group)-i)))
                discrepancies.append(adjusted-actual)
        check(checks, "Holm_step_down_"+target, discrepancies, 1e-14, len(discrepancies))
    ref, proxy = bio.p_true_holm < .05, bio.p_pred_holm < .05
    _require((bio.type_I_vs_reference == (~ref & proxy)).all() and
             (bio.type_II_vs_reference == (ref & ~proxy)).all() and
             (bio.sign_reversal == ((bio.delta_pred*bio.delta_true < 0) &
              (bio.delta_pred.abs() > TOL) & (bio.delta_true.abs() > TOL))).all(), "decision flags")
    _require(rec.n_mc.eq(np.where(rec.unit.eq("patient"), N_REAL, N_SIM*m7.REPS)).all(),
             "simulation denominators")
    grid = reg[reg.section == "spatial_validation"]
    _require((len(grid), grid.model.nunique(), grid.marker_axis.nunique()) == (12, 3, 2)
             and grid.n_mc.eq(N_REAL).all() and grid.sharp_endpoints.all() and
             ((grid.stage1_min <= grid.theta_true+TOL) & (grid.theta_true <= grid.stage1_max+TOL)).all(),
             "invalid regional stage")
    for subset, label in ((rec, "contrast"), (grid, "regions")):
        target = subset.delta_true if label == "contrast" else subset.theta_true
        check(checks, "GPPI_mean_"+label, subset.gppi_mean-target-subset.gppi_bias,
              1e-14, len(subset))
        check(checks, "MCSE_ratio_"+label,
              subset.abs_bias_over_mcse-subset.gppi_bias.abs()/subset.mcse_bias,
              1e-12, len(subset))
        check(checks, "expected_cost_"+label, subset.expected_cost/subset.cost_units-subset.f,
              1e-13, len(subset))
        check(checks, "MC_moments_"+label,
              subset.gppi_mse-subset.gppi_bias**2-(subset.n_mc-1)*subset.mcse_bias**2,
              1e-12, len(subset))
        for method in ("e", "ht_e", "eb", "cgf", "eb_opt", "wald"):
            fields = subset.filter(regex=f"^{method}_(coverage|empty|bias_detection|sign_detection|sign_recovery|wrong_sign)$")
            _require(fields.shape[1] == 6 and np.isfinite(fields).all().all() and
                     (fields >= 0).all().all() and (fields <= 1).all().all() and
                     (subset[method+"_width"] >= 0).all(), "invalid CI statistics")
            count = fields.mul(subset.n_mc, axis=0).to_numpy()
            check(checks, f"empirical_counts_{label}_{method}", count-np.rint(count), 1e-10, count.size)
            check(checks, f"direction_partition_{label}_{method}",
                  fields[method+"_sign_detection"]-fields[method+"_sign_recovery"]-fields[method+"_wrong_sign"],
                  1e-13, len(subset))


def main():
    checks = []
    verify_signed(checks)
    eps = endpoints(checks)
    verify_field_math(checks, eps)
    verify_joint_enumeration(checks, eps)
    stage_one(eps, all_bounds(eps, checks), checks)
    stage_two(eps, checks)
    regions(checks)
    verify_outputs(checks)
    _require(len({r["check"] for r in checks}) == len(checks), "duplicate verification rows")
    save(checks, "verification_checks")


if __name__ == "__main__":
    main()


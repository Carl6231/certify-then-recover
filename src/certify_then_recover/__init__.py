"""Certify and recover spatial cell mixing on fixed tissue graphs."""

from importlib import import_module

__version__ = "1.0.0"

# Avoid preloading a command module when it is run with python -m.
_API = {
    "identification": ("FieldGraph", "build_edges", "mixing_stats", "solve_bounds", "solve_radius"),
    "certify": ("conformal_quantile", "fit_split_conformal"),
    "multigraph_msight": ("mixing", "ftb", "mu_ftb", "delta_ftb", "solve_msight_bounds"),
    "active_audit": ("solve_bounds_fixed",),
    "recover_gppi": ("probabilities", "roi_beta", "roi_estimate"),
    "evalue_sharpening": ("exact_eb_evalue_ci", "tight_graph_support"),
    "joint_pipeline": ("SPLITS", "designs", "route_plan", "combine"),
}
__all__ = ["__version__", "E_eb_opt", *(name for names in _API.values() for name in names)]


def __getattr__(name):
    for module, names in _API.items():
        if name in names:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def E_eb_opt(y, a, p, bounds, keep, x=None, starts=None, order=None, *,
             alpha=.05, intersect_observed=False):
    """Invert the exact observed-residual e-value. See exact_eb_evalue_ci for inputs."""
    from .evalue_sharpening import OPT, exact_eb_evalue_ci

    return exact_eb_evalue_ci(y, a, p, bounds, keep, x, starts, order,
                              method=OPT, alpha=alpha, intersect_observed=intersect_observed)

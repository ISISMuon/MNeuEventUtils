"""
Benchmarks package for NeXus event histogramming comparing Scipp, Mantid, and MNeuEventLib.
"""

from .nexus_utils import (
    DEFAULT_HIST_MAX_TIME_NS,
    DEFAULT_HIST_MIN_TIME_NS,
    DEFAULT_HIST_N_BINS,
    probe_n_spec,
    probe_nexus_binning,
)

__all__ = [
    "ScippNexusData",
    "run_scipp_full_workflow",
    "run_mantid_full_workflow",
    "HAS_MANTID",
    "DEFAULT_HIST_MIN_TIME_NS",
    "DEFAULT_HIST_MAX_TIME_NS",
    "DEFAULT_HIST_N_BINS",
    "compare_file",
    "generate_latex_table",
    "measure_startup_times",
    "print_startup_summary",
    "probe_n_spec",
    "probe_nexus_binning",
    "save_latex_table",
]


def __getattr__(name: str):
    if name in (
        "compare_file",
        "generate_latex_table",
        "measure_startup_times",
        "print_startup_summary",
        "save_latex_table",
        "main",
    ):
        from . import compare_benchmarks as _cb
        return getattr(_cb, name)
    elif name in ("ScippNexusData", "run_scipp_full_workflow"):
        try:
            from .scipp_nexus import ScippNexusData, run_scipp_full_workflow
            return ScippNexusData if name == "ScippNexusData" else run_scipp_full_workflow
        except ImportError:
            return None
    elif name in ("run_mantid_full_workflow", "HAS_MANTID"):
        try:
            from .mantid_nexus import run_mantid_full_workflow, HAS_MANTID
            return HAS_MANTID if name == "HAS_MANTID" else run_mantid_full_workflow
        except ImportError:
            return False if name == "HAS_MANTID" else None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


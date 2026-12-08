"""
Benchmarks package for NeXus event histogramming comparing Scipp, Mantid, and MNeuEventLib.
"""
try:
    from .scipp_nexus import ScippNexusData, run_scipp_full_workflow
except ImportError:
    ScippNexusData, run_scipp_full_workflow = None, None

try:
    from .mantid_nexus import run_mantid_full_workflow, HAS_MANTID
except ImportError:
    run_mantid_full_workflow, HAS_MANTID = None, False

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
    "probe_n_spec",
    "probe_nexus_binning",
]


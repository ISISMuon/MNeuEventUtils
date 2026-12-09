"""
Benchmark runner for MNeuEventLib NeXus event data loading and histogram calculation.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path
from typing import Optional, Union

import h5py
import numpy as np

# Ensure parent and package directories are on sys.path
_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent.parent
for _p in (str(_DIR), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Try importing MNeuEventLib
try:
    from MNeuEventLib import Data as MNeuData
    HAS_MNEUEVENTLIB = True
except ImportError:
    try:
        import mneueventlib
        MNeuData = mneueventlib.Data
        HAS_MNEUEVENTLIB = True
    except ImportError:
        HAS_MNEUEVENTLIB = False

try:
    from .nexus_utils import (
        DEFAULT_HIST_MAX_TIME_NS,
        DEFAULT_HIST_MIN_TIME_NS,
        DEFAULT_HIST_N_BINS,
        probe_n_spec,
        probe_nexus_binning,
    )
except (ImportError, ValueError):
    from nexus_utils import (
        DEFAULT_HIST_MAX_TIME_NS,
        DEFAULT_HIST_MIN_TIME_NS,
        DEFAULT_HIST_N_BINS,
        probe_n_spec,
        probe_nexus_binning,
    )


def run_mneueventlib_full_workflow(
    filepath: Union[str, Path],
    n_spec: int,
    chunk_size: int = 1_000_000,
    n_bins: int = 2048,
    min_time_ns: float = 0.0,
    max_time_ns: float = 32768.0,
    min_amp: Optional[float] = None,
    log_filters: Optional[list[tuple[str, float, float]]] = None,
) -> tuple[np.ndarray, int, float]:
    """
    Execute full end-to-end MNeuEventLib workflow: file loading, configuration, and calculation.
    """
    if not HAS_MNEUEVENTLIB:
        raise ImportError(
            "MNeuEventLib is not installed or cannot be imported in the current environment."
        )

    p = str(filepath)
    t0 = time.perf_counter()
    m_data = MNeuData(p, n_spec)
    # MNeuEventLib expects TOF in microseconds
    m_data.set_histogram_settings(min_time_ns * 1e-3, max_time_ns * 1e-3, n_bins)
    if min_amp is not None:
        m_data.set_ampl_baseline(min_amp)
    if log_filters:
        for idx, (log_name, lower, upper) in enumerate(log_filters):
            m_data.add_log_filter(f"filter_{idx}_{log_name}", log_name, lower, upper)
    result = m_data.calculate()
    hist = result.get_histogram()
    n_events = result.get_n_events()
    elapsed = time.perf_counter() - t0
    return hist, n_events, elapsed


def run_mneueventlib_benchmark(
    filepath: Union[str, Path],
    n_spec: Optional[int] = None,
    chunk_size: int = 1_000_000,
    n_bins: Optional[int] = None,
    min_time_ns: Optional[float] = None,
    max_time_ns: Optional[float] = None,
    min_amp: Optional[float] = None,
    log_filters: Optional[list[tuple[str, float, float]]] = None,
    repeats: int = 3,
):
    filepath = Path(filepath)
    binning = probe_nexus_binning(
        filepath,
        n_spec=n_spec,
        n_bins=n_bins,
        min_time_ns=min_time_ns,
        max_time_ns=max_time_ns,
    )
    effective_spec = binning.n_spec
    effective_bins = binning.n_bins
    effective_min = binning.min_time_ns
    effective_max = binning.mneu_max_time_ns

    times = []
    hist = None
    events_count = 0

    for _ in range(repeats):
        hist, events_count, dt = run_mneueventlib_full_workflow(
            filepath=filepath,
            n_spec=effective_spec,
            chunk_size=chunk_size,
            n_bins=effective_bins,
            min_time_ns=effective_min,
            max_time_ns=effective_max,
            min_amp=min_amp,
            log_filters=log_filters,
        )
        times.append(dt)

    avg_time = float(np.mean(times))
    min_time = float(np.min(times))
    throughput = (events_count / avg_time) * 1e-6 if avg_time > 0 else 0.0

    print("=" * 72)
    print(" MNEUEVENTLIB END-TO-END LOAD + CALCULATE BENCHMARK")
    print("=" * 72)
    print(f"File:         {filepath.name}")
    print(f"Events:       {events_count:,}")
    print(f"Spectra:      {effective_spec}")
    print(f"Settings:     bins={effective_bins}, TOF range=[{effective_min:.1f}, {effective_max:.1f}] ns")
    if min_amp is not None:
        print(f"Amp Filter:   min_amp={min_amp}")
    if log_filters:
        filters_str = ", ".join(f"{name} in [{low}, {high}]" for name, low, high in log_filters)
        print(f"Log Filter:   {filters_str}")
    print(f"Repeats:      {repeats}")
    print("-" * 72)
    print(f"{'Implementation':<18} | {'Min Time':<11} | {'Mean Time':<11} | {'Throughput':<15} | {'Events':<12}")
    print("-" * 72)
    print(
        f"{'MNeuEventLib':<18} | {min_time * 1e3:8.2f} ms | {avg_time * 1e3:8.2f} ms | {throughput:10.2f} M/s | {events_count:<12,}"
    )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark MNeuEventLib NeXus event loading and calculation."
    )
    parser.add_argument(
        "files",
        nargs="*",
        default=["SIM00000001.nxs"],
        help="Path(s) or glob pattern(s) to NeXus file(s) (.nxs). Default: SIM00000001.nxs",
    )
    parser.add_argument(
        "--n-spec",
        type=int,
        default=None,
        help="Number of detector spectra. If omitted, inferred from the file.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1_000_000,
        help="Chunk size (number of events). Default: 1,000,000",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=None,
        help="Number of time-of-flight histogram bins. Default: detector_1/time_of_flight or 2048.",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=None,
        help="Minimum TOF bound (ns). Default: detector_1/time_of_flight or 0.0.",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=None,
        help="Maximum TOF bound (ns). Default: detector_1/time_of_flight or 32768.0.",
    )
    parser.add_argument(
        "--min-amp",
        type=float,
        default=None,
        help="Optional minimum pulse height / amplitude filter.",
    )
    parser.add_argument(
        "--log-filter",
        nargs=3,
        action="append",
        metavar=("LOG", "LOWER", "UPPER"),
        help="Filter events by sample log value range [lower, upper], e.g. --log-filter Temperature 0 45",
    )
    parser.add_argument(
        "--temp-filter",
        nargs=2,
        type=float,
        metavar=("LOWER", "UPPER"),
        help="Convenience flag for Temperature log filter, e.g. --temp-filter 0 45",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of benchmark repetitions. Default: 3",
    )

    args = parser.parse_args()

    # Parse log filters
    log_filters: list[tuple[str, float, float]] = []
    if args.log_filter:
        for name, low, high in args.log_filter:
            log_filters.append((name, float(low), float(high)))
    if args.temp_filter:
        log_filters.append(("Temperature", float(args.temp_filter[0]), float(args.temp_filter[1])))

    file_list: list[str] = []
    for pattern in args.files:
        matched = glob.glob(pattern)
        if matched:
            file_list.extend(matched)
        else:
            file_list.append(pattern)

    seen = set()
    unique_files = []
    for f in file_list:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)

    for idx, filepath in enumerate(unique_files):
        if idx > 0:
            print("\n")
        run_mneueventlib_benchmark(
            filepath=filepath,
            n_spec=args.n_spec,
            chunk_size=args.chunk_size,
            n_bins=args.n_bins,
            min_time_ns=args.min_time,
            max_time_ns=args.max_time,
            min_amp=args.min_amp,
            log_filters=log_filters if log_filters else None,
            repeats=args.repeats,
        )


if __name__ == "__main__":
    main()

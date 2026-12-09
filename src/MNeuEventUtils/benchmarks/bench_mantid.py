"""
Benchmark runner for Mantid NeXus event data loading and histogramming.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np

# Ensure parent and package directories are on sys.path
_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent.parent
for _p in (str(_DIR), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .mantid_nexus import HAS_MANTID, run_mantid_full_workflow
    from .nexus_utils import probe_nexus_binning
except (ImportError, ValueError):
    from mantid_nexus import HAS_MANTID, run_mantid_full_workflow
    from nexus_utils import probe_nexus_binning


def run_mantid_benchmark(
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
    if not HAS_MANTID:
        print("[ERROR] Mantid is not available in the current environment.", file=sys.stderr)
        return

    filepath = Path(filepath)
    binning = probe_nexus_binning(
        filepath,
        n_spec=n_spec,
        n_bins=n_bins,
        min_time_ns=min_time_ns,
        max_time_ns=max_time_ns,
    )
    effective_spec = binning.n_spec

    times = []
    hist = None
    events_count = 0

    for _ in range(repeats):
        hist, events_count, dt = run_mantid_full_workflow(
            filepath=filepath,
            n_spec=effective_spec,
            chunk_size=chunk_size,
            n_bins=binning.n_bins,
            min_time_ns=binning.min_time_ns,
            max_time_ns=binning.max_time_ns,
            min_amp=min_amp,
            log_filters=log_filters,
            tof_edges_ns=binning.tof_edges_ns,
        )
        times.append(dt)

    avg_time = float(np.mean(times))
    min_time = float(np.min(times))
    throughput = (events_count / avg_time) * 1e-6 if avg_time > 0 else 0.0

    print("=" * 72)
    print(" MANTID END-TO-END LOAD + REBIN BENCHMARK")
    print("=" * 72)
    print(f"File:         {filepath.name}")
    print(f"Events:       {events_count:,}")
    print(f"Spectra:      {effective_spec}")
    print(f"Settings:     bins={binning.n_bins}, TOF range=[{binning.min_time_ns:.1f}, {binning.max_time_ns:.1f}] ns")
    if log_filters:
        filters_str = ", ".join(f"{name} in [{low}, {high}]" for name, low, high in log_filters)
        print(f"Log Filter:   {filters_str}")
    print(f"Repeats:      {repeats}")
    print("-" * 72)
    print(f"{'Implementation':<18} | {'Min Time':<11} | {'Mean Time':<11} | {'Throughput':<15} | {'Events':<12}")
    print("-" * 72)
    print(
        f"{'Mantid':<18} | {min_time * 1e3:8.2f} ms | {avg_time * 1e3:8.2f} ms | {throughput:10.2f} M/s | {events_count:<12,}"
    )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Mantid NeXus event loading and rebinning."
    )
    parser.add_argument(
        "files",
        nargs="*",
        default=["SIM*1.nxs"],
        help="NeXus files or glob patterns to process",
    )
    parser.add_argument(
        "--n-spec",
        type=int,
        default=None,
        help="Number of spectra. If None, auto-probed from file.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1_000_000,
        help="Chunk size for processing (default: 1,000,000)",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=None,
        help="Number of TOF histogram bins. Default: detector_1/time_of_flight or 2048.",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=None,
        help="Min TOF in nanoseconds. Default: detector_1/time_of_flight or 0.0.",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=None,
        help="Max TOF in nanoseconds. Default: detector_1/time_of_flight or 32768.0.",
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
        help="Filter events by sample log value range [lower, upper]",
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
        run_mantid_benchmark(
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

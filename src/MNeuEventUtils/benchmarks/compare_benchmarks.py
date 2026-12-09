"""
Comparison benchmark runner between Scipp, Mantid, and MNeuEventLib for NeXus event data.

Runs end-to-end load + histogram workflows for available libraries, compares numerical
equality of histograms and event counts (including against `detector_1/counts` when present),
and reports timing, throughput, and speedup metrics.
"""

from __future__ import annotations

import argparse
import gc
import glob
import sys
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

# Ensure parent and package directories are on sys.path
_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent.parent
for _p in (str(_DIR), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .scipp_nexus import run_scipp_full_workflow
    HAS_SCIPP = True
except (ImportError, ValueError):
    try:
        from scipp_nexus import run_scipp_full_workflow
        HAS_SCIPP = True
    except ImportError:
        HAS_SCIPP = False
        run_scipp_full_workflow = None

try:
    from .mantid_nexus import HAS_MANTID, run_mantid_full_workflow
except (ImportError, ValueError):
    try:
        from mantid_nexus import HAS_MANTID, run_mantid_full_workflow
    except ImportError:
        HAS_MANTID = False
        run_mantid_full_workflow = None

try:
    from .bench_mneueventlib import (
        HAS_MNEUEVENTLIB,
        run_mneueventlib_full_workflow,
    )
    from .nexus_utils import (
        align_histogram_to_detector_1,
        load_detector_1_counts,
        probe_nexus_binning,
    )
except (ImportError, ValueError):
    from bench_mneueventlib import (
        HAS_MNEUEVENTLIB,
        run_mneueventlib_full_workflow,
    )
    from nexus_utils import (
        align_histogram_to_detector_1,
        load_detector_1_counts,
        probe_nexus_binning,
    )

try:
    from ..counts.compare_counts import (
        CountsComparisonResult,
        compare_counts,
        is_last_bin_incomplete,
    )
except (ImportError, ValueError):
    try:
        from MNeuEventUtils.counts.compare_counts import (
            CountsComparisonResult,
            compare_counts,
            is_last_bin_incomplete,
        )
    except (ImportError, ValueError):
        from compare_counts import (
            CountsComparisonResult,
            compare_counts,
            is_last_bin_incomplete,
        )


def compare_file(
    filepath: Union[str, Path],
    n_spec: Optional[int] = None,
    chunk_size: int = 1_000_000,
    n_bins: Optional[int] = None,
    min_time_ns: Optional[float] = None,
    max_time_ns: Optional[float] = None,
    min_amp: Optional[float] = None,
    log_filters: Optional[list[tuple[str, float, float]]] = None,
    max_events: Optional[int] = None,
    workers: Optional[int] = None,
    repeats: int = 5,
    label: Optional[str] = None,
) -> dict:
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    binning = probe_nexus_binning(
        filepath,
        n_spec=n_spec,
        n_bins=n_bins,
        min_time_ns=min_time_ns,
        max_time_ns=max_time_ns,
    )
    effective_spec = binning.n_spec
    mode_name = label or ("Filtered" if log_filters else "Unfiltered")
    last_bin_is_inc = is_last_bin_incomplete(binning.tof_edges_ns)

    # Load reference target counts upfront if present
    target_counts = None
    if binning.has_counts and not log_filters and min_amp is None:
        target_counts = load_detector_1_counts(filepath)

    s_times, m_times, man_times = [], [], []
    s_hist, m_hist, man_hist = None, None, None
    s_ev, m_ev, man_ev = 0, 0, 0

    # 1. Run Scipp
    if HAS_SCIPP:
        for _ in range(repeats):
            s_hist, s_ev, dt_s = run_scipp_full_workflow(
                filepath=filepath,
                n_spec=effective_spec,
                chunk_size=chunk_size,
                n_bins=binning.n_bins,
                min_time_ns=binning.min_time_ns,
                max_time_ns=binning.max_time_ns,
                min_amp=min_amp,
                log_filters=log_filters,
                max_events=max_events,
                workers=workers,
                tof_edges_ns=binning.tof_edges_ns,
            )
            s_times.append(dt_s)
        gc.collect()

    # 2. Run Mantid
    if HAS_MANTID:
        for _ in range(repeats):
            try:
                man_hist, man_ev, dt_man = run_mantid_full_workflow(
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
                man_times.append(dt_man)
            except Exception as e:
                print(f"[WARNING] Mantid execution failed: {e}", file=sys.stderr)
                break
        gc.collect()

    # 3. Run MNeuEventLib
    if HAS_MNEUEVENTLIB:
        for _ in range(repeats):
            m_hist, m_ev, dt_m = run_mneueventlib_full_workflow(
                filepath=filepath,
                n_spec=effective_spec,
                chunk_size=chunk_size,
                n_bins=binning.n_bins,
                min_time_ns=binning.min_time_ns,
                max_time_ns=binning.mneu_max_time_ns,
                min_amp=min_amp,
                log_filters=log_filters,
            )
            m_times.append(dt_m)
        gc.collect()

    # Compute statistics
    def calc_stats(times, events):
        if not times:
            return 0.0, 0.0, 0.0
        mean = float(np.mean(times))
        min_v = float(np.min(times))
        thru = (events / mean) * 1e-6 if mean > 0 else 0.0
        return mean, min_v, thru

    s_mean, s_min, s_throughput = calc_stats(s_times, s_ev)
    man_mean, man_min, man_throughput = calc_stats(man_times, man_ev)
    m_mean, m_min, m_throughput = calc_stats(m_times, m_ev)

    # Cross-engine verification vs MNeuEventLib
    scipp_comp: Optional[CountsComparisonResult] = None
    mantid_comp: Optional[CountsComparisonResult] = None

    last_bin_is_inc = (
        is_last_bin_incomplete(binning.tof_edges_ns)
        if binning.tof_edges_ns is not None
        else False
    )

    if HAS_MNEUEVENTLIB and m_hist is not None:
        if HAS_SCIPP and s_hist is not None:
            s_vals = s_hist.values if hasattr(s_hist, "values") else s_hist
            scipp_comp = compare_counts(
                actual=s_vals,
                reference=m_hist,
                spectrum_index=binning.spectrum_index,
                period_index=binning.period_index,
                tof_edges=binning.tof_edges_ns,
                exclude_last_bin=False,
                engine_name="Scipp",
                reference_name="MNeuEventLib",
            )

        if HAS_MANTID and man_hist is not None:
            mantid_comp = compare_counts(
                actual=man_hist,
                reference=m_hist,
                spectrum_index=binning.spectrum_index,
                period_index=binning.period_index,
                is_period_summed=True,
                tof_edges=binning.tof_edges_ns,
                exclude_last_bin=False,
                engine_name="Mantid",
                reference_name="MNeuEventLib",
            )

    # Verification against detector_1/counts (when unfiltered and present)
    counts_checks = {}
    if target_counts is not None:
        if HAS_SCIPP and s_hist is not None:
            counts_checks["Scipp"] = compare_counts(
                actual=s_hist.values,
                reference=target_counts,
                spectrum_index=binning.spectrum_index,
                period_index=binning.period_index,
                is_period_summed=False,
                tof_edges=binning.tof_edges_ns,
                exclude_last_bin=last_bin_is_inc,
                engine_name="Scipp",
            )
        if HAS_MANTID and man_hist is not None:
            counts_checks["Mantid"] = compare_counts(
                actual=man_hist,
                reference=target_counts,
                spectrum_index=binning.spectrum_index,
                period_index=binning.period_index,
                is_period_summed=True,
                tof_edges=binning.tof_edges_ns,
                exclude_last_bin=last_bin_is_inc,
                engine_name="Mantid",
            )
        if HAS_MNEUEVENTLIB and m_hist is not None:
            counts_checks["MNeuEventLib"] = compare_counts(
                actual=m_hist,
                reference=target_counts,
                spectrum_index=binning.spectrum_index,
                period_index=binning.period_index,
                is_period_summed=False,
                tof_edges=binning.tof_edges_ns,
                exclude_last_bin=last_bin_is_inc,
                engine_name="MNeuEventLib",
            )

    speedup_scipp = s_mean / m_mean if (s_mean > 0 and m_mean > 0) else 0.0
    speedup_mantid = man_mean / m_mean if (man_mean > 0 and m_mean > 0) else 0.0

    # Build dynamically formatted comparison table
    active_cols = []
    if HAS_SCIPP and s_times:
        active_cols.append(("Scipp", s_ev, s_mean, s_min, s_throughput))
    if HAS_MANTID and man_times:
        active_cols.append(("Mantid", man_ev, man_mean, man_min, man_throughput))
    if HAS_MNEUEVENTLIB and m_times:
        active_cols.append(("MNeuEventLib", m_ev, m_mean, m_min, m_throughput))

    table_width = 24 + len(active_cols) * 24

    bin_source = (
        f"detector_1/time_of_flight ({binning.tof_unit})"
        if binning.from_detector_1
        else "MNeuEventLib defaults"
    )

    print("=" * table_width)
    print(f" BENCHMARK COMPARISON: {filepath.name} [{mode_name}]")
    print("=" * table_width)
    print(f"File:           {filepath.name}")
    print(f"Spectra:        {effective_spec}")
    print(f"Binning Source: {bin_source}")
    print(
        f"Settings:       bins={binning.n_bins}, TOF=[{binning.min_time_ns:.1f}, {binning.max_time_ns:.1f}] ns"
    )
    if min_amp is not None:
        print(f"Amp Filter:     min_amp={min_amp}")
    if log_filters:
        filters_str = ", ".join(f"{name} in [{low}, {high}]" for name, low, high in log_filters)
        print(f"Log Filter:     {filters_str}")
    print(f"Repeats:        {repeats}")
    print("-" * table_width)

    header = f"{'Metric':<22}"
    for name, _, _, _, _ in active_cols:
        header += f" | {name:<21}"
    print(header)
    print("-" * table_width)

    events_row = f"{'Events Processed':<22}"
    for _, ev, _, _, _ in active_cols:
        events_row += f" | {ev:<21,}"
    print(events_row)

    mean_row = f"{'Mean Time':<22}"
    for _, _, mean, _, _ in active_cols:
        mean_row += f" | {mean * 1e3:10.2f} ms        "
    print(mean_row)

    min_row = f"{'Min Time':<22}"
    for _, _, _, min_v, _ in active_cols:
        min_row += f" | {min_v * 1e3:10.2f} ms        "
    print(min_row)

    thru_row = f"{'Throughput':<22}"
    for _, _, _, _, thru in active_cols:
        thru_row += f" | {thru:10.2f} M events/s"
    print(thru_row)

    print("-" * table_width)

    if HAS_MNEUEVENTLIB and m_times:
        if HAS_SCIPP and s_times and scipp_comp is not None:
            if scipp_comp.match:
                scipp_status = "EXACT (0 difference)"
            elif np.isnan(scipp_comp.max_abs_diff):
                scipp_status = "Shape mismatch"
            else:
                scipp_status = f"Max Diff: {int(scipp_comp.max_abs_diff)}, Total Diff: {int(scipp_comp.total_abs_diff):,}, Event Diff: {scipp_comp.net_count_diff:+d}"
            print(f"Scipp vs MNeuEventLib:  {scipp_status}")
            print(
                f"Speedup vs Scipp:       MNeuEventLib is {speedup_scipp:.2f}x {'faster' if speedup_scipp >= 1.0 else 'slower'}"
            )
        if HAS_MANTID and man_times and mantid_comp is not None:
            if mantid_comp.match:
                mantid_status = "EXACT (0 difference)"
            elif np.isnan(mantid_comp.max_abs_diff):
                mantid_status = "Shape mismatch"
            else:
                mantid_status = f"Max Diff: {int(mantid_comp.max_abs_diff)}, Total Diff: {int(mantid_comp.total_abs_diff):,}, Event Diff: {mantid_comp.net_count_diff:+d}"
            print(f"Mantid vs MNeuEventLib: {mantid_status}")
            print(
                f"Speedup vs Mantid:      MNeuEventLib is {speedup_mantid:.2f}x {'faster' if speedup_mantid >= 1.0 else 'slower'}"
            )

    if counts_checks:
        print("-" * table_width)
        last_bin_excluded = any(res.last_bin_excluded for res in counts_checks.values())
        exclusion_msg = " (incomplete last bin excluded)" if last_bin_excluded else ""
        print(f"Reference detector_1/counts (shape={target_counts.shape}, sum={int(np.sum(target_counts)):,}){exclusion_msg}:")
        for engine, res in counts_checks.items():
            if res.match:
                status = "EXACT (0 difference)"
            elif np.isnan(res.max_abs_diff):
                status = "Shape mismatch"
            else:
                status = f"Max Diff: {int(res.max_abs_diff)}, Total Diff: {int(res.total_abs_diff):,}, Event Diff: {res.net_count_diff:+d}"
            print(f"  {engine:<14} vs counts: {status}")

    print("=" * table_width + "\n")

    return {
        "file": str(filepath),
        "mode": mode_name,
        "scipp_mean_ms": s_mean * 1e3,
        "mantid_mean_ms": man_mean * 1e3,
        "mneu_mean_ms": m_mean * 1e3,
        "speedup_vs_mantid": speedup_mantid,
        "speedup_vs_scipp": speedup_scipp,
    }


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="Compare Scipp, Mantid, and MNeuEventLib on NeXus event datasets."
    )
    parser.add_argument(
        "files",
        nargs="*",
        default=["SIM*1.nxs"],
        help="NeXus files or glob patterns to process (default: SIM*1.nxs)",
    )
    parser.add_argument(
        "--n-spec",
        type=int,
        default=None,
        help="Number of spectra (default: auto-probe from file)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1_000_000,
        help="Chunk size for processing (default: 1,000,000)",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=None,
        help="Number of TOF histogram bins (default: detector_1/time_of_flight or 2048)",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=None,
        help="Min TOF in ns (default: detector_1/time_of_flight or 0.0)",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=None,
        help="Max TOF in ns (default: detector_1/time_of_flight or 32768.0)",
    )
    parser.add_argument(
        "--min-amp",
        type=float,
        default=None,
        help="Optional minimum pulse amplitude threshold",
    )
    parser.add_argument(
        "--filter-temp",
        action="store_true",
        help="Include a test pass with Temperature log filter in [0, 45]",
    )
    parser.add_argument(
        "--both-modes",
        action="store_true",
        default=False,
        help="Run both Unfiltered and Temperature [0, 45] Filtered comparisons",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of benchmark repetitions (default: 5)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker threads/processes for Scipp chunking",
    )
    args = parser.parse_args(argv)

    engines = []
    if HAS_SCIPP:
        engines.append("Scipp")
    if HAS_MANTID:
        engines.append("Mantid")
    if HAS_MNEUEVENTLIB:
        engines.append("MNeuEventLib")

    print(f"Available benchmark engines: {', '.join(engines) if engines else 'None'}")

    matched_files: list[Path] = []
    for pattern in args.files:
        p = Path(pattern)
        if p.exists() and p.is_file():
            matched_files.append(p)
        else:
            found = [Path(f) for f in glob.glob(str(pattern))]
            if found:
                matched_files.extend(found)
            else:
                found_root = [Path(f) for f in glob.glob(str(_ROOT / pattern))]
                matched_files.extend(found_root)

    matched_files = sorted(list(dict.fromkeys(matched_files)))

    if not matched_files:
        print(f"No files matched patterns: {args.files}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(matched_files)} file(s) to benchmark: {[f.name for f in matched_files]}\n")

    for file in matched_files:
        compare_file(
            filepath=file,
            n_spec=args.n_spec,
            chunk_size=args.chunk_size,
            n_bins=args.bins,
            min_time_ns=args.min_time,
            max_time_ns=args.max_time,
            min_amp=args.min_amp,
            log_filters=None,
            workers=args.workers,
            repeats=args.repeats,
            label="Unfiltered",
        )

        if args.both_modes or args.filter_temp:
            compare_file(
                filepath=file,
                n_spec=args.n_spec,
                chunk_size=args.chunk_size,
                n_bins=args.bins,
                min_time_ns=args.min_time,
                max_time_ns=args.max_time,
                min_amp=args.min_amp,
                log_filters=[("Temperature", 0.0, 45.0)],
                workers=args.workers,
                repeats=args.repeats,
                label="Filtered (Temperature [0, 45])",
            )


if __name__ == "__main__":
    main()

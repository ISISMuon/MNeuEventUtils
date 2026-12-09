"""
Verification and detailed comparison tools for histograms against NeXus detector_1/counts.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

# Ensure parent package directories are on sys.path
_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent.parent
for _p in (str(_DIR), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from ..benchmarks.nexus_utils import (
        align_histogram_to_detector_1,
        load_detector_1_counts,
        probe_nexus_binning,
    )
    from ..benchmarks.bench_mneueventlib import (
        HAS_MNEUEVENTLIB,
        run_mneueventlib_full_workflow,
    )
except (ImportError, ValueError):
    try:
        from MNeuEventUtils.benchmarks.nexus_utils import (
            align_histogram_to_detector_1,
            load_detector_1_counts,
            probe_nexus_binning,
        )
        from MNeuEventUtils.benchmarks.bench_mneueventlib import (
            HAS_MNEUEVENTLIB,
            run_mneueventlib_full_workflow,
        )
    except (ImportError, ValueError):
        from nexus_utils import (
            align_histogram_to_detector_1,
            load_detector_1_counts,
            probe_nexus_binning,
        )
        from bench_mneueventlib import (
            HAS_MNEUEVENTLIB,
            run_mneueventlib_full_workflow,
        )

# Re-export submodules for full backward compatibility
from .models import CountsComparisonResult
from .comparison import (
    align_histogram,
    compare_counts,
    find_adjacent_pairs,
    find_mismatch_patterns,
    is_last_bin_incomplete,
)
from .reporting import print_counts_analysis
from .plotting import (
    plot_counts_difference,
    plot_difference_bars,
)

__all__ = [
    "CountsComparisonResult",
    "align_histogram",
    "compare_counts",
    "compare_histograms",
    "find_adjacent_pairs",
    "find_mismatch_patterns",
    "is_last_bin_incomplete",
    "main",
    "plot_counts_difference",
    "plot_difference_bars",
    "print_counts_analysis",
]


def compare_histograms(
    filename: Union[str, Path],
    n_spec: Optional[int] = None,
    exclude_last_bin: Optional[bool] = None,
    show_both_cases: bool = False,
    engine_name: str = "MNeuEventLib",
    plot: bool = False,
    save_plot: Optional[Union[str, Path]] = None,
    plot_period: int = 0,
    max_clusters: int = 25,
) -> Optional[CountsComparisonResult]:
    """
    Compare MNeuEventLib TOF histogram against NeXus detector_1/counts in-depth.

    Parameters
    ----------
    filename : str or Path
        Path to the NeXus (.nxs) file.
    n_spec : Optional[int]
        Number of spectra to allocate (default: max spectrum_index + 1).
    exclude_last_bin : Optional[bool]
        Force excluding or including the last bin. If None, auto-detected.
    show_both_cases : bool
        If True, displays both Case 1 (excluding last bin) and Case 2 (all bins).
    engine_name : str
        Display name for the engine in reports.
    plot : bool
        If True, display an interactive matplotlib bar chart of count differences.
    save_plot : Optional[str or Path]
        Path to save the matplotlib plot.
    plot_period : int
        Period index to plot if multi-period data (default: 0).
    max_clusters : int
        Maximum number of mismatch clusters to show in detail on bar charts (default: 25).
    """
    if not HAS_MNEUEVENTLIB:
        print("[ERROR] MNeuEventLib is not installed or importable.", file=sys.stderr)
        return None

    filepath = Path(filename)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    binning = probe_nexus_binning(filepath, n_spec=n_spec)
    nexus_counts = load_detector_1_counts(filepath)
    if nexus_counts is None:
        print(f"[ERROR] No detector_1/counts dataset found in {filepath.name}", file=sys.stderr)
        return None

    mne_hist, _, _ = run_mneueventlib_full_workflow(
        filepath=filepath,
        n_spec=binning.n_spec,
        n_bins=binning.n_bins,
        min_time_ns=binning.min_time_ns,
        max_time_ns=binning.mneu_max_time_ns,
    )

    last_bin_is_inc = is_last_bin_incomplete(binning.tof_edges_ns)
    tof_edges = binning.tof_edges_ns
    spectrum_index = binning.spectrum_index
    period_index = binning.period_index
    n_bins = binning.n_bins
    tof_min = binning.min_time_ns

    if show_both_cases and last_bin_is_inc:
        res_case1 = compare_counts(
            actual=mne_hist,
            reference=nexus_counts,
            spectrum_index=spectrum_index,
            period_index=period_index,
            is_period_summed=False,
            tof_edges=tof_edges,
            exclude_last_bin=True,
            engine_name=engine_name,
        )
        case1_title = f"CASE 1: IGNORING LAST BIN (Bins 0..{n_bins - 2}, TOF {tof_min:.1f} to {tof_edges[-2]:.1f})"
        print_counts_analysis(res_case1, title=case1_title, spectrum_index=spectrum_index)

        res_case2 = compare_counts(
            actual=mne_hist,
            reference=nexus_counts,
            spectrum_index=spectrum_index,
            period_index=period_index,
            is_period_summed=False,
            tof_edges=tof_edges,
            exclude_last_bin=False,
            engine_name=engine_name,
        )
        case2_title = f"CASE 2: ALL BINS (Bins 0..{n_bins - 1}, Full Range)"
        print_counts_analysis(res_case2, title=case2_title, spectrum_index=spectrum_index)

        if plot or save_plot:
            save1 = (
                Path(save_plot).with_stem(f"{Path(save_plot).stem}_case1")
                if save_plot
                else None
            )
            save2 = (
                Path(save_plot).with_stem(f"{Path(save_plot).stem}_case2")
                if save_plot
                else None
            )
            plot_difference_bars(
                res_case1,
                title=f"{filepath.name} - Case 1 (Excl. Last Bin)",
                save_path=save1,
                show=plot and not save_plot,
                period_idx=plot_period,
                max_clusters=max_clusters,
            )
            plot_difference_bars(
                res_case2,
                title=f"{filepath.name} - Case 2 (All Bins)",
                save_path=save2,
                show=plot,
                period_idx=plot_period,
                max_clusters=max_clusters,
            )

        return res_case1

    # Single case
    result = compare_counts(
        actual=mne_hist,
        reference=nexus_counts,
        spectrum_index=spectrum_index,
        period_index=period_index,
        is_period_summed=False,
        tof_edges=tof_edges,
        exclude_last_bin=exclude_last_bin,
        engine_name=engine_name,
    )

    if result.last_bin_excluded and tof_edges is not None:
        title = f"CASE 1: IGNORING LAST BIN (Bins 0..{n_bins - 2}, TOF {tof_min:.1f} to {tof_edges[-2]:.1f})"
    else:
        title = f"COUNT COMPARISON: {engine_name} vs NeXus (Bins 0..{n_bins - 1})"

    print_counts_analysis(result, title=title, spectrum_index=spectrum_index)

    if plot or save_plot:
        plot_difference_bars(
            result,
            title=f"{filepath.name} - {title}",
            save_path=save_plot,
            show=plot,
            period_idx=plot_period,
            max_clusters=max_clusters,
        )

    return result


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="Detailed comparison between MNeuEventLib histograms and NeXus detector_1/counts."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Path(s) or glob pattern(s) to NeXus (.nxs) files.",
    )
    parser.add_argument(
        "--n-spec",
        type=int,
        default=None,
        help="Number of spectra to allocate (default: inferred from detector_1/spectrum_index).",
    )
    parser.add_argument(
        "--both-cases",
        action="store_true",
        help="If the last bin is incomplete, display both Case 1 (excluding last bin) and Case 2 (all bins).",
    )
    parser.add_argument(
        "--all-bins",
        action="store_true",
        help="Force comparing all bins without excluding incomplete last bin.",
    )
    parser.add_argument(
        "--exclude-last-bin",
        action="store_true",
        help="Force excluding the last bin from comparison.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display an interactive matplotlib bar chart of count differences.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        metavar="PATH",
        help="Save the matplotlib plot to a file (e.g. diff_plot.png).",
    )
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=25,
        metavar="N",
        help="Maximum number of individual mismatch clusters to show in detail on bar charts (default: 25).",
    )
    parser.add_argument(
        "--plot-period",
        type=int,
        default=0,
        metavar="IDX",
        help="Period index to plot for multi-period data (default: 0).",
    )

    args = parser.parse_args(argv)

    resolved_files = []
    for pattern in args.files:
        matches = glob.glob(pattern)
        if matches:
            resolved_files.extend(matches)
        else:
            resolved_files.append(pattern)

    for fpath in resolved_files:
        print(f"\nProcessing: {fpath}")
        exclude_opt = None
        if args.all_bins:
            exclude_opt = False
        elif args.exclude_last_bin:
            exclude_opt = True

        save_p = None
        if args.save_plot:
            if len(resolved_files) > 1:
                p = Path(args.save_plot)
                save_p = p.with_name(f"{Path(fpath).stem}_{p.name}")
            else:
                save_p = args.save_plot

        compare_histograms(
            filename=fpath,
            n_spec=args.n_spec,
            exclude_last_bin=exclude_opt,
            show_both_cases=args.both_cases,
            plot=args.plot,
            save_plot=save_p,
            plot_period=args.plot_period,
            max_clusters=args.max_clusters,
        )


if __name__ == "__main__":
    main()

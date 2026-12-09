"""
Terminal reporting and breakdown formatting for count comparisons.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .models import CountsComparisonResult


def print_counts_analysis(
    result: CountsComparisonResult,
    title: Optional[str] = None,
    spectrum_index: Optional[np.ndarray] = None,
):
    """
    Print an in-depth breakdown of the comparison between computed histogram and NeXus counts.
    """
    title_str = title or f"COUNT COMPARISON: {result.engine_name} vs {result.reference_name}"
    print(f"\n{'=' * 70}")
    print(f" {title_str}")
    print(f"{'=' * 70}")
    print(f"Total bins evaluated:                     {result.total_bins:,}")
    print(f"{result.engine_name:<26} total counts: {result.actual_total:,}")
    print(f"{result.reference_name:<26} total counts: {result.reference_total:,}")
    print(
        f"Net count difference ({result.engine_name[:3]} - {result.reference_name[:3]}):   {result.net_count_diff:+,}"
    )
    print(f"Total absolute difference:                {int(result.total_abs_diff):,}")
    print(
        f"Exact matching bins:                      {result.exact_matches:,} / {result.total_bins:,} ({result.pct_matches:.5f}%)"
    )
    print(
        f"Mismatched bins:                          {result.mismatched_bins:,} ({result.pct_mismatches:.5f}%)"
    )
    if result.mismatched_bins > 0:
        print(
            f"  Adjacent paired bins (±1 boundary):     {result.paired_bins:,} ({result.adjacent_pairs:,} pairs)"
        )
        if result.triplets > 0:
            print(
                f"  3-bin triplet clusters (sum = 0):       {result.triplet_bins:,} ({result.triplets:,} triplets)"
            )
        print(
            f"  Unpaired / isolated mismatched bins:    {result.unpaired_bins:,}"
        )
    print(
        f"Max absolute difference in a single bin:  {int(result.max_abs_diff)} count(s)"
    )
    print(
        f"Max individual bin % difference ({result.reference_name[:3].lower()} > 0):{result.max_pct_diff_ref:.2f}%"
    )
    print(
        f"Max individual bin % diff (either > 0):   {result.max_pct_diff_rel:.2f}%"
    )

    if result.diff_distribution:
        print("\nAbsolute difference distribution among mismatched bins:")
        for d, count_d in sorted(result.diff_distribution.items()):
            print(f"  |diff| = {d:2d}: {count_d:6,d} bins")

    if result.top_differences:
        print(f"\nTop 5 largest % differences (relative to {result.reference_name}):")
        for item in result.top_differences:
            spec_display = item.get("spectrum_id", item.get("spectrum_row", 0))
            c_idx = item.get("bin_idx", 0)
            act_val = item.get("actual", 0)
            ref_val = item.get("reference", 0)
            diff_val = item.get("diff", 0)
            pct_val = item.get("pct_diff", 0.0)
            print(
                f"  Det #{spec_display:5d}, TOF bin #{c_idx:3d}: "
                f"{result.engine_name[:3]}={act_val:2d}, {result.reference_name[:3]}={ref_val:2d}, "
                f"diff={diff_val:+2d}, pct_diff={pct_val:.2f}%"
            )

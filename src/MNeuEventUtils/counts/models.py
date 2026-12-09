"""
Data models for histogram and counts comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


@dataclass
class CountsComparisonResult:
    """Detailed result of comparing a computed histogram against detector_1/counts."""

    match: bool
    max_abs_diff: float
    total_abs_diff: float
    net_count_diff: int
    total_bins: int
    exact_matches: int
    pct_matches: float
    mismatched_bins: int
    pct_mismatches: float
    max_pct_diff_ref: float
    max_pct_diff_rel: float
    adjacent_pairs: int = 0
    paired_bins: int = 0
    triplets: int = 0
    triplet_bins: int = 0
    unpaired_bins: int = 0
    pairs_list: list[dict] = field(default_factory=list)
    triplets_list: list[dict] = field(default_factory=list)
    diff_distribution: dict[int, int] = field(default_factory=dict)
    top_differences: list[dict] = field(default_factory=list)
    last_bin_excluded: bool = False
    engine_name: str = "Computed"
    reference_name: str = "NeXus"
    actual_shape: tuple = ()
    reference_shape: tuple = ()
    actual_total: int = 0
    reference_total: int = 0
    difference_array: Optional[np.ndarray] = None
    spectrum_index: Optional[np.ndarray] = None
    tof_edges: Optional[np.ndarray] = None

    def __iter__(self):
        """Allow tuple unpacking: match, max_diff, total_diff, ev_diff = result."""
        return iter((self.match, self.max_abs_diff, self.total_abs_diff, self.net_count_diff))

    def __getitem__(self, index: int):
        return (self.match, self.max_abs_diff, self.total_abs_diff, self.net_count_diff)[index]

    def plot_bars(
        self,
        period_idx: int = 0,
        title: Optional[str] = None,
        save_path: Optional[Union[str, Path]] = None,
        show: bool = True,
        max_clusters: int = 25,
        ax: Optional[Any] = None,
    ):
        """Generate a clear matplotlib bar chart of count differences and mismatch clusters."""
        from .plotting import plot_difference_bars

        return plot_difference_bars(
            self,
            period_idx=period_idx,
            title=title,
            save_path=save_path,
            show=show,
            max_clusters=max_clusters,
            ax=ax,
        )

    def plot(
        self,
        period_idx: int = 0,
        title: Optional[str] = None,
        save_path: Optional[Union[str, Path]] = None,
        show: bool = True,
        max_clusters: int = 25,
        ax: Optional[Any] = None,
    ):
        """Generate a bar chart plot of count differences."""
        return self.plot_bars(
            period_idx=period_idx,
            title=title,
            save_path=save_path,
            show=show,
            max_clusters=max_clusters,
            ax=ax,
        )

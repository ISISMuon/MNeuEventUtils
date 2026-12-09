"""
Counts and histogram comparison module.
"""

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


def __getattr__(name: str):
    if name in ("compare_histograms", "main"):
        from . import compare_counts as _cc
        return getattr(_cc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")



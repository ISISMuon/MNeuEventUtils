"""
Matplotlib bar chart and visualization tools for histogram vs counts differences,
with dedicated separate views for adjacent pairs, 3-bin triplets, and isolated mismatches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from .models import CountsComparisonResult
from .comparison import find_mismatch_patterns


def plot_difference_bars(
    result_or_diff: Union[CountsComparisonResult, np.ndarray],
    spectrum_index: Optional[np.ndarray] = None,
    period_idx: int = 0,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    max_clusters: int = 25,
    ax: Optional[Any] = None,
):
    """
    Generate a clear matplotlib bar chart of count differences with separate panels
    for adjacent pairs and 3-bin triplets.

    Parameters
    ----------
    result_or_diff : CountsComparisonResult or np.ndarray
        Either a `CountsComparisonResult` containing `difference_array`, or a 2D/3D signed difference array.
    spectrum_index : Optional[np.ndarray]
        Array of spectrum numbers corresponding to the rows of the difference array.
    period_idx : int
        Index of the period to plot if difference array is 3D (default: 0).
    title : Optional[str]
        Plot title.
    save_path : Optional[str or Path]
        If provided, saves the figure to this file path.
    show : bool
        If True, calls `plt.show()` (ignored if save_path is provided and show is False).
    max_clusters : int
        Maximum number of individual clusters to show in detail per panel (default: 25).
    ax : Optional[matplotlib.axes.Axes]
        Existing matplotlib Axes to plot onto (only used when a single panel is rendered).

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The matplotlib Figure or Axes object.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for plotting. Please install matplotlib."
        ) from e

    engine_name = "Events"
    reference_name = "Counts"
    tof_edges = None
    diff_dist = {}
    total_abs_diff = 0.0
    net_count_diff = 0
    last_bin_excluded = False

    if isinstance(result_or_diff, CountsComparisonResult):
        diff_arr = result_or_diff.difference_array
        if diff_arr is None:
            raise ValueError(
                "The CountsComparisonResult does not have a difference_array stored."
            )
        if spectrum_index is None:
            spectrum_index = result_or_diff.spectrum_index
        tof_edges = result_or_diff.tof_edges
        engine_name = result_or_diff.engine_name
        reference_name = result_or_diff.reference_name
        diff_dist = result_or_diff.diff_distribution
        total_abs_diff = result_or_diff.total_abs_diff
        net_count_diff = result_or_diff.net_count_diff
        last_bin_excluded = result_or_diff.last_bin_excluded
    else:
        diff_arr = np.asarray(result_or_diff)
        total_abs_diff = float(np.sum(np.abs(diff_arr)))
        net_count_diff = int(np.sum(diff_arr))

    # Extract 2D slice
    if diff_arr.ndim == 3:
        if period_idx >= diff_arr.shape[0]:
            raise IndexError(
                f"period_idx {period_idx} is out of bounds for array with {diff_arr.shape[0]} periods."
            )
        z = diff_arr[period_idx, :, :]
    elif diff_arr.ndim == 2:
        z = diff_arr
    else:
        raise ValueError(f"Difference array must be 2D or 3D, got {diff_arr.ndim}D.")

    n_spectra, n_bins = z.shape
    if spectrum_index is not None and len(spectrum_index) == n_spectra:
        y = np.asarray(spectrum_index)
    else:
        y = np.arange(n_spectra)

    # Detect mismatch pattern clusters (adjacent pairs, triplets, and isolated)
    pairs_list, triplets_list, n_paired_bins, n_triplet_bins, n_unpaired_bins = find_mismatch_patterns(z)
    n_mismatches = int(np.count_nonzero(z))

    # Identify isolated bins not in pairs or triplets
    visited_coords = set()
    for p_info in pairs_list:
        r = p_info["spectrum"]
        visited_coords.add((r, p_info["bin_left"]))
        visited_coords.add((r, p_info["bin_right"]))
    for t_info in triplets_list:
        r = t_info["spectrum"]
        for c in t_info["bins"]:
            if z[r, c] != 0:
                visited_coords.add((r, c))

    nz_r, nz_c = np.where(z != 0)
    isolated_list = []
    for r, c in zip(nz_r, nz_c):
        if (r, c) not in visited_coords:
            isolated_list.append({"spectrum": int(r), "bin": int(c), "diff": int(z[r, c])})

    # Prepare pair data structures
    pairs_data = []
    for p_info in pairs_list:
        r = p_info["spectrum"]
        c0, c1 = p_info["bin_left"], p_info["bin_right"]
        z0, z1 = p_info["diff_left"], p_info["diff_right"]
        s_val = y[r]
        label = f"Det {s_val}\nBin {c0}"
        pairs_data.append({
            "spectrum_row": r,
            "spectrum_id": s_val,
            "bins": (c0, c1),
            "diffs": (z0, z1),
            "label": label,
        })
    pairs_data.sort(key=lambda d: (d["spectrum_row"], d["bins"][0]))

    # Prepare triplet data structures
    triplets_data = []
    for t_info in triplets_list:
        r = t_info["spectrum"]
        c0, c1, c2 = t_info["bins"]
        z0, z1, z2 = t_info["diffs"]
        s_val = y[r]
        label = f"Det {s_val}\nBins {c0}..{c2}"
        triplets_data.append({
            "spectrum_row": r,
            "spectrum_id": s_val,
            "bins": (c0, c1, c2),
            "diffs": (z0, z1, z2),
            "label": label,
        })
    triplets_data.sort(key=lambda d: (d["spectrum_row"], d["bins"][0]))

    # Prepare isolated data structures
    isolated_data = []
    for iso in isolated_list:
        r = iso["spectrum"]
        c = iso["bin"]
        z_val = iso["diff"]
        s_val = y[r]
        label = f"Det {s_val}\nBin {c}"
        isolated_data.append({
            "spectrum_row": r,
            "spectrum_id": s_val,
            "bins": (c,),
            "diffs": (z_val,),
            "label": label,
        })
    isolated_data.sort(key=lambda d: (d["spectrum_row"], d["bins"][0]))

    # Subtitle summary
    min_val = float(np.min(z)) if z.size > 0 else 0.0
    max_val = float(np.max(z)) if z.size > 0 else 0.0

    desc_parts = []
    if len(pairs_data) > 0:
        desc_parts.append(f"{len(pairs_data)} adjacent pairs ({n_paired_bins} bins)")
    if len(triplets_data) > 0:
        desc_parts.append(f"{len(triplets_data)} triplets ({n_triplet_bins} bins)")
    if n_unpaired_bins > 0:
        desc_parts.append(f"{n_unpaired_bins} unpaired")

    pattern_str = (" | Pattern: " + ", ".join(desc_parts)) if desc_parts else ""
    if pattern_str and n_unpaired_bins == 0 and n_mismatches > 0:
        pattern_str += " (net sum = 0)"

    subtitle = (
        f"Min Diff: {int(min_val):+d} | Max Diff: {int(max_val):+d} | "
        f"Total Abs Diff: {int(total_abs_diff):,} | "
        f"Net Diff ({engine_name[:3]}-{reference_name[:3]}): {net_count_diff:+,}"
        f"{pattern_str}"
    )
    if last_bin_excluded:
        subtitle += " | Incomplete last bin excluded"

    default_title = f"Count Differences: {engine_name} vs {reference_name}"
    if diff_arr.ndim == 3 and diff_arr.shape[0] > 1:
        default_title += f" (Period {period_idx})"
    main_title = title or default_title

    # Legend elements
    legend_handles = [
        Patch(facecolor="#d32f2f", edgecolor="black", label=f"+ Diff (more in {engine_name[:3]})"),
        Patch(facecolor="#1976d2", edgecolor="black", label=f"- Diff (less in {engine_name[:3]})"),
        Patch(facecolor="white", edgecolor="black", hatch="//", label="Bin +1 (pair/triplet)"),
        Patch(facecolor="white", edgecolor="black", hatch="xx", label="Bin +2 (triplet)"),
    ]

    has_pairs = len(pairs_data) > 0
    has_triplets = len(triplets_data) > 0
    has_isolated = len(isolated_data) > 0
    total_clusters = len(pairs_data) + len(triplets_data) + len(isolated_data)

    created_fig = False

    # Case 1: Exact Match (0 mismatches)
    if total_clusters == 0:
        if ax is None:
            created_fig = True
            fig, ax_plot = plt.subplots(figsize=(10, 5), dpi=120)
        else:
            fig = ax.get_figure()
            ax_plot = ax

        ax_plot.text(
            0.5,
            0.5,
            f"EXACT MATCH\n0 differences across all {n_spectra * n_bins:,} evaluated bins\n(Total Counts: {int(np.sum(z)):,})",
            transform=ax_plot.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#2e7d32",
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#e8f5e9", edgecolor="#2e7d32", linewidth=1.5),
        )
        ax_plot.set_title(f"{main_title}\n{subtitle}", fontsize=11, pad=10)
        ax_plot.set_xticks([])
        ax_plot.set_yticks([])

    # Case 2: Only Pairs present (and <= max_clusters)
    elif has_pairs and not has_triplets and not has_isolated and len(pairs_data) <= max_clusters:
        if ax is None:
            created_fig = True
            fig_w = max(10, min(18, len(pairs_data) * 0.95 + 2.5))
            fig, ax_plot = plt.subplots(figsize=(fig_w, 6.0), dpi=120)
        else:
            fig = ax.get_figure()
            ax_plot = ax

        _draw_pair_bars(ax_plot, pairs_data)
        ax_plot.set_title(
            f"{main_title}\n{subtitle}\nAdjacent Pairs Detail (±1 TOF Bin Shift Cancellation)",
            fontsize=11,
            pad=10,
        )
        ax_plot.legend(handles=legend_handles[:3], loc="upper right", fontsize=8.5, framealpha=0.92)
        if created_fig:
            fig.tight_layout()

    # Case 3: Only Triplets present (and <= max_clusters)
    elif has_triplets and not has_pairs and not has_isolated and len(triplets_data) <= max_clusters:
        if ax is None:
            created_fig = True
            fig_w = max(10, min(18, len(triplets_data) * 1.1 + 2.5))
            fig, ax_plot = plt.subplots(figsize=(fig_w, 6.0), dpi=120)
        else:
            fig = ax.get_figure()
            ax_plot = ax

        _draw_triplet_bars(ax_plot, triplets_data)
        ax_plot.set_title(
            f"{main_title}\n{subtitle}\n3-Bin Triplet Clusters (Sum = 0 Cancellation)",
            fontsize=11,
            pad=10,
        )
        ax_plot.legend(handles=legend_handles, loc="upper right", fontsize=8.5, framealpha=0.92)
        if created_fig:
            fig.tight_layout()

    # Case 4: Both Pairs and Triplets present (manageable counts <= max_clusters) -> Stacked dedicated subplots
    elif (has_pairs or has_triplets) and total_clusters <= max_clusters:
        active_panels = []
        if has_pairs:
            active_panels.append(("pairs", pairs_data))
        if has_triplets:
            active_panels.append(("triplets", triplets_data))
        if has_isolated:
            active_panels.append(("isolated", isolated_data))

        n_panels = len(active_panels)
        created_fig = True
        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=(12, 4.2 * n_panels),
            dpi=120,
            squeeze=False,
        )

        for i, (p_type, p_data) in enumerate(active_panels):
            cur_ax = axes[i, 0]
            if p_type == "pairs":
                _draw_pair_bars(cur_ax, p_data)
                cur_ax.set_title(f"Adjacent Pairs (±1 TOF Bin Shift Cancellation) — {len(p_data)} pairs", fontsize=10.5, pad=6)
                cur_ax.legend(handles=legend_handles[:3], loc="upper right", fontsize=8, framealpha=0.92)
            elif p_type == "triplets":
                _draw_triplet_bars(cur_ax, p_data)
                cur_ax.set_title(f"3-Bin Triplet Clusters (Sum = 0 Cancellation) — {len(p_data)} triplets", fontsize=10.5, pad=6)
                cur_ax.legend(handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.92)
            else:
                _draw_isolated_bars(cur_ax, p_data)
                cur_ax.set_title(f"Unpaired / Isolated Bins — {len(p_data)} bins", fontsize=10.5, pad=6)
                cur_ax.legend(handles=legend_handles[:2], loc="upper right", fontsize=8, framealpha=0.92)

        fig.suptitle(f"{main_title}\n{subtitle}", fontsize=11, y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.96])

    # Case 5: Large number of clusters (> max_clusters) -> Overview + Separate Sampled Pairs & Triplets Panels
    else:
        created_fig = True
        # Determine number of detail rows
        detail_panels = []
        if has_pairs:
            detail_panels.append(("pairs", pairs_data[:max_clusters], len(pairs_data)))
        if has_triplets:
            detail_panels.append(("triplets", triplets_data[:max_clusters], len(triplets_data)))
        if has_isolated:
            detail_panels.append(("isolated", isolated_data[:max_clusters], len(isolated_data)))

        n_detail_rows = len(detail_panels)
        total_rows = 1 + n_detail_rows
        height_ratios = [1.0] + [1.1] * n_detail_rows
        fig = plt.figure(figsize=(14, 4.0 * total_rows), dpi=120)
        gs = fig.add_gridspec(
            total_rows,
            2,
            height_ratios=height_ratios,
            top=0.93,
            bottom=0.06,
            left=0.07,
            right=0.96,
            hspace=0.45,
            wspace=0.25,
        )

        ax_pattern = fig.add_subplot(gs[0, 0])
        ax_dist = fig.add_subplot(gs[0, 1])

        # Subplot 1: Pattern Breakdown
        p_labels = ["Adjacent Pairs\n(±1 shift)", "3-Bin Triplets\n(sum = 0)", "Unpaired\n/ Isolated"]
        p_counts = [len(pairs_data), len(triplets_data), len(isolated_data)]
        p_bins = [n_paired_bins, n_triplet_bins, n_unpaired_bins]
        p_colors = ["#fbc02d", "#4caf50", "#ef5350"]

        bars = ax_pattern.bar(p_labels, p_counts, color=p_colors, edgecolor="black", linewidth=0.8, width=0.55)
        for bar, c_val, b_val in zip(bars, p_counts, p_bins):
            h = bar.get_height()
            if h > 0:
                ax_pattern.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max(p_counts) * 0.02,
                    f"{c_val:,} clusters\n({b_val:,} bins)",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax_pattern.set_title("Mismatch Pattern Breakdown", fontsize=10.5, pad=6)
        ax_pattern.set_ylabel("Number of Clusters", fontsize=9)
        ax_pattern.set_ylim(0, max(p_counts) * 1.25 if p_counts else 1)
        ax_pattern.grid(True, linestyle="--", alpha=0.3, axis="y")

        # Subplot 2: |diff| distribution
        if not diff_dist and max_val > 0:
            for d in range(1, int(max_val) + 1):
                cnt = int(np.sum(np.abs(z) == d))
                if cnt > 0:
                    diff_dist[d] = cnt

        if diff_dist:
            d_keys = sorted(diff_dist.keys())
            d_labels = [f"|diff| = {k}" for k in d_keys]
            d_vals = [diff_dist[k] for k in d_keys]
            d_bars = ax_dist.bar(d_labels, d_vals, color="#42a5f5", edgecolor="black", linewidth=0.8, width=0.5)
            for bar, val in zip(d_bars, d_vals):
                h = bar.get_height()
                ax_dist.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max(d_vals) * 0.02,
                    f"{val:,} bins\n({val / n_mismatches * 100:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
            ax_dist.set_title("Absolute Difference Magnitude Distribution", fontsize=10.5, pad=6)
            ax_dist.set_ylabel("Number of Bins", fontsize=9)
            ax_dist.set_ylim(0, max(d_vals) * 1.25)
            ax_dist.grid(True, linestyle="--", alpha=0.3, axis="y")
        else:
            ax_dist.text(0.5, 0.5, "No differences", ha="center", va="center")

        # Detail Subplots for each category
        for row_idx, (p_type, subset_data, full_cnt) in enumerate(detail_panels, start=1):
            cur_ax = fig.add_subplot(gs[row_idx, :])
            if p_type == "pairs":
                _draw_pair_bars(cur_ax, subset_data)
                cur_ax.set_title(
                    f"Adjacent Pairs Detail (First {len(subset_data)} of {full_cnt:,} pairs, ±1 Shift Cancellation)",
                    fontsize=10.5,
                    pad=6,
                )
                cur_ax.legend(handles=legend_handles[:3], loc="upper right", fontsize=8, framealpha=0.92)
            elif p_type == "triplets":
                _draw_triplet_bars(cur_ax, subset_data)
                cur_ax.set_title(
                    f"3-Bin Triplets Detail (First {len(subset_data)} of {full_cnt:,} triplets, Sum = 0 Cancellation)",
                    fontsize=10.5,
                    pad=6,
                )
                cur_ax.legend(handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.92)
            else:
                _draw_isolated_bars(cur_ax, subset_data)
                cur_ax.set_title(
                    f"Unpaired / Isolated Bins Detail (First {len(subset_data)} of {full_cnt:,} bins)",
                    fontsize=10.5,
                    pad=6,
                )
                cur_ax.legend(handles=legend_handles[:2], loc="upper right", fontsize=8, framealpha=0.92)

        fig.suptitle(f"{main_title}\n{subtitle}", fontsize=11, y=0.98)

    if save_path:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, bbox_inches="tight")
        print(f"[INFO] Bar chart plot saved to: {out_p}")

    if show and created_fig:
        plt.show()

    return fig if created_fig else ax


def _draw_pair_bars(ax, pairs_data: list[dict]):
    """Draw adjacent pair bar groups (2 bars per pair)."""
    idx = np.arange(len(pairs_data))
    w = 0.28
    for i, p in enumerate(pairs_data):
        z0, z1 = p["diffs"]
        ax.bar(
            i - w / 2,
            z0,
            width=w,
            color="#d32f2f" if z0 > 0 else "#1976d2",
            edgecolor="black",
            linewidth=0.6,
        )
        ax.bar(
            i + w / 2,
            z1,
            width=w,
            color="#d32f2f" if z1 > 0 else "#1976d2",
            edgecolor="black",
            linewidth=0.6,
            hatch="//",
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(idx)
    ax.set_xticklabels(
        [p["label"] for p in pairs_data],
        fontsize=8,
        rotation=0 if len(pairs_data) <= 15 else 45,
        ha="center" if len(pairs_data) <= 15 else "right",
    )
    ax.set_ylabel("Count Diff", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3, axis="y")

    all_vals = [d for p in pairs_data for d in p["diffs"]]
    y_min = min(all_vals) if all_vals else -1
    y_max = max(all_vals) if all_vals else 1
    ax.set_ylim(min(y_min - 0.55, -1.5), max(y_max + 0.55, 1.5))


def _draw_triplet_bars(ax, triplets_data: list[dict]):
    """Draw 3-bin triplet bar groups (3 bars per triplet)."""
    idx = np.arange(len(triplets_data))
    w = 0.22
    for i, t in enumerate(triplets_data):
        z0, z1, z2 = t["diffs"]
        for val, offset, h_style in [
            (z0, -w, None),
            (z1, 0, "//"),
            (z2, w, "xx"),
        ]:
            c = "#d32f2f" if val > 0 else ("#1976d2" if val < 0 else "#e0e0e0")
            ax.bar(
                i + offset,
                val,
                width=w,
                color=c,
                edgecolor="black",
                linewidth=0.6,
                hatch=h_style,
            )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(idx)
    ax.set_xticklabels(
        [t["label"] for t in triplets_data],
        fontsize=8,
        rotation=0 if len(triplets_data) <= 15 else 45,
        ha="center" if len(triplets_data) <= 15 else "right",
    )
    ax.set_ylabel("Count Diff", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3, axis="y")

    all_vals = [d for t in triplets_data for d in t["diffs"] if d != 0]
    y_min = min(all_vals) if all_vals else -1
    y_max = max(all_vals) if all_vals else 1
    ax.set_ylim(min(y_min - 0.55, -1.5), max(y_max + 0.55, 1.5))


def _draw_isolated_bars(ax, isolated_data: list[dict]):
    """Draw isolated mismatch bars (1 bar per bin)."""
    idx = np.arange(len(isolated_data))
    w = 0.35
    for i, iso in enumerate(isolated_data):
        (z_val,) = iso["diffs"]
        ax.bar(
            i,
            z_val,
            width=w,
            color="#d32f2f" if z_val > 0 else "#1976d2",
            edgecolor="black",
            linewidth=0.6,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(idx)
    ax.set_xticklabels(
        [iso["label"] for iso in isolated_data],
        fontsize=8,
        rotation=0 if len(isolated_data) <= 15 else 45,
        ha="center" if len(isolated_data) <= 15 else "right",
    )
    ax.set_ylabel("Count Diff", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3, axis="y")

    all_vals = [d for iso in isolated_data for d in iso["diffs"]]
    y_min = min(all_vals) if all_vals else -1
    y_max = max(all_vals) if all_vals else 1
    ax.set_ylim(min(y_min - 0.55, -1.5), max(y_max + 0.55, 1.5))


# Alias
plot_counts_difference = plot_difference_bars

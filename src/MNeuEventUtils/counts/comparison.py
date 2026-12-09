"""
Comparison algorithms and pattern analysis between computed histograms and NeXus counts.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Ensure parent package directories are on sys.path for direct script execution
_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent.parent
for _p in (str(_DIR), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from ..benchmarks.nexus_utils import (
        align_histogram_to_detector_1,
        is_last_bin_incomplete,
    )
except (ImportError, ValueError):
    try:
        from MNeuEventUtils.benchmarks.nexus_utils import (
            align_histogram_to_detector_1,
            is_last_bin_incomplete,
        )
    except (ImportError, ValueError):
        from nexus_utils import (
            align_histogram_to_detector_1,
            is_last_bin_incomplete,
        )

from .models import CountsComparisonResult

# Alias for backward compatibility
align_histogram = align_histogram_to_detector_1


def find_mismatch_patterns(
    diff_arr: np.ndarray,
) -> tuple[list[dict], list[dict], int, int, int]:
    """
    Detect pattern clusters (adjacent pairs and 3-bin triplets) along TOF bins
    within the same spectrum.

    Parameters
    ----------
    diff_arr : np.ndarray
        2D (n_spec, n_bins) or 3D (n_periods, n_spec, n_bins) difference array.

    Returns
    -------
    tuple[list[dict], list[dict], int, int, int]
        (pairs_list, triplets_list, paired_bins, triplet_bins, unpaired_bins)
    """
    diff = np.asarray(diff_arr)
    if diff.ndim == 2:
        diff_3d = diff[np.newaxis, :, :]
    elif diff.ndim == 3:
        diff_3d = diff
    else:
        raise ValueError(f"Expected 2D or 3D difference array, got {diff.ndim}D.")

    total_mismatches = int(np.count_nonzero(diff_3d))
    pairs: list[dict] = []
    triplets: list[dict] = []
    paired_bins = 0
    triplet_bins = 0

    for p in range(diff_3d.shape[0]):
        slice_z = diff_3d[p]
        nz_r, nz_c = np.where(slice_z != 0)
        visited = set()
        for r, c in zip(nz_r, nz_c):
            if (r, c) in visited:
                continue

            # 1. Check for immediate adjacent pair: (c, c+1) summing to 0
            if (
                c + 1 < slice_z.shape[1]
                and slice_z[r, c + 1] != 0
                and (slice_z[r, c] + slice_z[r, c + 1] == 0)
            ):
                pairs.append({
                    "period": p,
                    "spectrum": int(r),
                    "bin_left": int(c),
                    "bin_right": int(c + 1),
                    "diff_left": int(slice_z[r, c]),
                    "diff_right": int(slice_z[r, c + 1]),
                })
                visited.add((r, c))
                visited.add((r, c + 1))
                paired_bins += 2
                continue

            # 2. Check for 3-bin triplet: (c, c+1, c+2) summing to 0
            if (
                c + 2 < slice_z.shape[1]
                and (r, c + 1) not in visited
                and (r, c + 2) not in visited
                and (slice_z[r, c] + slice_z[r, c + 1] + slice_z[r, c + 2] == 0)
            ):
                nz_in_triplet = [k for k in (c, c + 1, c + 2) if slice_z[r, k] != 0]
                if len(nz_in_triplet) >= 2:
                    triplets.append({
                        "period": p,
                        "spectrum": int(r),
                        "bins": (int(c), int(c + 1), int(c + 2)),
                        "diffs": (int(slice_z[r, c]), int(slice_z[r, c + 1]), int(slice_z[r, c + 2])),
                        "non_zero_bins": len(nz_in_triplet),
                    })
                    for k in (c, c + 1, c + 2):
                        if slice_z[r, k] != 0:
                            visited.add((r, k))
                    triplet_bins += len(nz_in_triplet)
                    continue

    unpaired_bins = total_mismatches - paired_bins - triplet_bins
    return pairs, triplets, paired_bins, triplet_bins, unpaired_bins


def find_adjacent_pairs(
    diff_arr: np.ndarray,
) -> tuple[list[dict], int, int]:
    """
    Detect adjacent pairs of +k / -k count differences along adjacent TOF bins
    within the same spectrum.

    Parameters
    ----------
    diff_arr : np.ndarray
        2D (n_spec, n_bins) or 3D (n_periods, n_spec, n_bins) difference array.

    Returns
    -------
    tuple[list[dict], int, int]
        (pairs_list, total_paired_bins, total_unpaired_bins)
    """
    pairs, _, paired_bins, _, _ = find_mismatch_patterns(diff_arr)
    total_mismatches = int(np.count_nonzero(diff_arr))
    unpaired_bins = total_mismatches - paired_bins
    return pairs, paired_bins, unpaired_bins


def compare_counts(
    actual: np.ndarray,
    reference: np.ndarray,
    spectrum_index: Optional[np.ndarray] = None,
    period_index: Optional[np.ndarray] = None,
    is_period_summed: bool = False,
    tof_edges: Optional[np.ndarray] = None,
    exclude_last_bin: Optional[bool] = None,
    engine_name: str = "Computed",
    reference_name: str = "NeXus",
) -> CountsComparisonResult:
    """
    Compare a computed histogram array against a reference counts array.

    Parameters
    ----------
    actual : np.ndarray
        Computed histogram (2D or 3D).
    reference : np.ndarray
        Reference counts array (2D or 3D, e.g. from detector_1/counts).
    spectrum_index : Optional[np.ndarray]
        Mapping from detector rows to spectrum IDs.
    period_index : Optional[np.ndarray]
        Period index mapping if applicable.
    is_period_summed : bool
        Whether the actual array has periods summed into a single slice (e.g. Mantid).
    tof_edges : Optional[np.ndarray]
        Bin edges in TOF, used to auto-detect incomplete final bin.
    exclude_last_bin : Optional[bool]
        If True, excludes the final bin. If None, auto-detected from `tof_edges`.
    engine_name : str
        Display name for the engine (e.g. 'MNeuEventLib', 'Scipp', 'Mantid').
    reference_name : str
        Display name for the reference dataset (default 'NeXus').
    """
    ref_3d = np.asarray(reference)
    if ref_3d.ndim == 2:
        ref_3d = ref_3d[np.newaxis, :, :]

    act_arr = np.asarray(actual)
    if act_arr.ndim == 2:
        act_arr = act_arr[np.newaxis, :, :]

    if act_arr.ndim != 3 or ref_3d.ndim != 3:
        return CountsComparisonResult(
            match=False,
            max_abs_diff=float("nan"),
            total_abs_diff=float("nan"),
            net_count_diff=0,
            total_bins=0,
            exact_matches=0,
            pct_matches=0.0,
            mismatched_bins=0,
            pct_mismatches=100.0,
            max_pct_diff_ref=float("nan"),
            max_pct_diff_rel=float("nan"),
            engine_name=engine_name,
            reference_name=reference_name,
        )

    # Bin axis check
    if act_arr.shape[2] != ref_3d.shape[2]:
        return CountsComparisonResult(
            match=False,
            max_abs_diff=float("nan"),
            total_abs_diff=float("nan"),
            net_count_diff=0,
            total_bins=0,
            exact_matches=0,
            pct_matches=0.0,
            mismatched_bins=0,
            pct_mismatches=100.0,
            max_pct_diff_ref=float("nan"),
            max_pct_diff_rel=float("nan"),
            engine_name=engine_name,
            reference_name=reference_name,
        )

    # Spectra alignment if shapes differ and spectrum_index is given
    if spectrum_index is not None and act_arr.shape[1] != ref_3d.shape[1]:
        s_idx = np.asarray(spectrum_index, dtype=np.int64)
        target_len = len(s_idx)

        # Align act_arr to spectrum_index
        if act_arr.shape[1] != target_len:
            if int(np.max(s_idx)) < act_arr.shape[1]:
                act_arr = act_arr[:, s_idx, :]
            else:
                offset = int(np.max(s_idx)) - act_arr.shape[1] + 1
                if offset > 0 and int(np.min(s_idx)) >= offset:
                    act_arr = act_arr[:, s_idx - offset, :]

        # Align ref_3d to spectrum_index
        if ref_3d.shape[1] != target_len:
            if int(np.max(s_idx)) < ref_3d.shape[1]:
                ref_3d = ref_3d[:, s_idx, :]
            else:
                offset = int(np.max(s_idx)) - ref_3d.shape[1] + 1
                if offset > 0 and int(np.min(s_idx)) >= offset:
                    ref_3d = ref_3d[:, s_idx - offset, :]

    if act_arr.shape[1] != ref_3d.shape[1]:
        return CountsComparisonResult(
            match=False,
            max_abs_diff=float("nan"),
            total_abs_diff=float("nan"),
            net_count_diff=0,
            total_bins=0,
            exact_matches=0,
            pct_matches=0.0,
            mismatched_bins=0,
            pct_mismatches=100.0,
            max_pct_diff_ref=float("nan"),
            max_pct_diff_rel=float("nan"),
            engine_name=engine_name,
            reference_name=reference_name,
        )

    # Period alignment
    if is_period_summed or (ref_3d.shape[0] > 1 and act_arr.shape[0] == 1):
        ref_target = ref_3d.sum(axis=0, keepdims=True)
        act_target = act_arr[0:1, :, :]
    elif ref_3d.shape[0] == 1 and act_arr.shape[0] > 1:
        act_target = act_arr.sum(axis=0, keepdims=True)
        ref_target = ref_3d
    elif act_arr.shape[0] == ref_3d.shape[0]:
        act_target = act_arr
        ref_target = ref_3d
    elif (
        period_index is not None
        and len(period_index) == ref_3d.shape[0]
        and int(np.max(period_index)) < act_arr.shape[0]
    ):
        act_target = act_arr[period_index, :, :]
        ref_target = ref_3d
    else:
        return CountsComparisonResult(
            match=False,
            max_abs_diff=float("nan"),
            total_abs_diff=float("nan"),
            net_count_diff=0,
            total_bins=0,
            exact_matches=0,
            pct_matches=0.0,
            mismatched_bins=0,
            pct_mismatches=100.0,
            max_pct_diff_ref=float("nan"),
            max_pct_diff_rel=float("nan"),
            engine_name=engine_name,
            reference_name=reference_name,
        )

    # Determine whether to exclude incomplete last bin
    should_exclude = (
        is_last_bin_incomplete(tof_edges) if exclude_last_bin is None else bool(exclude_last_bin)
    )

    if should_exclude and ref_target.shape[2] > 1:
        act_eval = act_target[:, :, :-1]
        ref_eval = ref_target[:, :, :-1]
        last_bin_excluded = True
    else:
        act_eval = act_target
        ref_eval = ref_target
        last_bin_excluded = False

    abs_diff = np.abs(act_eval.astype(np.int64) - ref_eval.astype(np.int64))
    signed_diff = act_eval.astype(np.int64) - ref_eval.astype(np.int64)

    total_act = int(np.sum(act_eval))
    total_ref = int(np.sum(ref_eval))
    total_abs_diff = float(np.sum(abs_diff))
    max_abs_diff = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0

    exact_matches = int(np.sum(act_eval == ref_eval))
    total_bins = int(act_eval.size)
    pct_matches = (exact_matches / total_bins * 100.0) if total_bins > 0 else 100.0
    mismatched_bins = total_bins - exact_matches
    pct_mismatches = (mismatched_bins / total_bins * 100.0) if total_bins > 0 else 0.0
    net_diff = total_act - total_ref
    match = (max_abs_diff == 0.0) and (net_diff == 0)

    # Percentage differences
    mask_ref_pos = ref_eval > 0
    pct_diff_ref = np.zeros_like(ref_eval, dtype=np.float64)
    if np.any(mask_ref_pos):
        pct_diff_ref[mask_ref_pos] = (abs_diff[mask_ref_pos] / ref_eval[mask_ref_pos]) * 100.0
    max_pct_diff_ref = float(np.max(pct_diff_ref)) if pct_diff_ref.size > 0 else 0.0

    mask_either_pos = (ref_eval > 0) | (act_eval > 0)
    denom = np.maximum(ref_eval, act_eval).astype(np.float64)
    pct_diff_rel = np.zeros_like(ref_eval, dtype=np.float64)
    if np.any(mask_either_pos):
        pct_diff_rel[mask_either_pos] = (abs_diff[mask_either_pos] / denom[mask_either_pos]) * 100.0
    max_pct_diff_rel = float(np.max(pct_diff_rel)) if pct_diff_rel.size > 0 else 0.0

    diff_dist: dict[int, int] = {}
    if max_abs_diff > 0:
        for d in range(1, int(max_abs_diff) + 1):
            count_d = int(np.sum(abs_diff == d))
            if count_d > 0:
                diff_dist[d] = count_d

    top_diffs: list[dict] = []
    if pct_diff_ref.size > 0 and max_abs_diff > 0:
        sorted_indices = np.argsort(pct_diff_ref.ravel())[::-1]
        for idx in sorted_indices[:5]:
            if pct_diff_ref.ravel()[idx] == 0:
                break
            coords = np.unravel_index(idx, act_eval.shape)
            p_idx, r_idx, c_idx = coords
            spec_num = (
                int(spectrum_index[r_idx])
                if spectrum_index is not None and r_idx < len(spectrum_index)
                else int(r_idx)
            )
            top_diffs.append({
                "period_idx": int(p_idx),
                "spectrum_row": int(r_idx),
                "spectrum_id": spec_num,
                "bin_idx": int(c_idx),
                "actual": int(act_eval[p_idx, r_idx, c_idx]),
                "reference": int(ref_eval[p_idx, r_idx, c_idx]),
                "diff": int(signed_diff[p_idx, r_idx, c_idx]),
                "pct_diff": float(pct_diff_ref[p_idx, r_idx, c_idx]),
            })

    # Calculate pattern clusters (pairs and triplets)
    pairs_list, triplets_list, paired_bins_count, triplet_bins_count, unpaired_bins_count = (
        find_mismatch_patterns(signed_diff)
    )
    adjacent_pairs_count = len(pairs_list)
    triplets_count = len(triplets_list)

    return CountsComparisonResult(
        match=match,
        max_abs_diff=max_abs_diff,
        total_abs_diff=total_abs_diff,
        net_count_diff=net_diff,
        total_bins=total_bins,
        exact_matches=exact_matches,
        pct_matches=pct_matches,
        mismatched_bins=mismatched_bins,
        pct_mismatches=pct_mismatches,
        max_pct_diff_ref=max_pct_diff_ref,
        max_pct_diff_rel=max_pct_diff_rel,
        adjacent_pairs=adjacent_pairs_count,
        paired_bins=paired_bins_count,
        triplets=triplets_count,
        triplet_bins=triplet_bins_count,
        unpaired_bins=unpaired_bins_count,
        pairs_list=pairs_list,
        triplets_list=triplets_list,
        diff_distribution=diff_dist,
        top_differences=top_diffs,
        last_bin_excluded=last_bin_excluded,
        engine_name=engine_name,
        reference_name=reference_name,
        actual_shape=act_eval.shape,
        reference_shape=ref_eval.shape,
        actual_total=total_act,
        reference_total=total_ref,
        difference_array=signed_diff,
        spectrum_index=spectrum_index,
        tof_edges=tof_edges,
    )

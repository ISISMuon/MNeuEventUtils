"""
Synthetic NeXus (SIM*1.nxs) generator for unit testing MNeuEventUtils.

Creates valid NeXus HDF5 files adhering to ISIS event and histogram specifications
(including raw_data_1, detector_1, detector_1_events, instrument, selog, framelog).
Defaults for histogram binning match MNeuEventLib constants (2048 bins, 0 to 32768 ns).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Union

import h5py
import numpy as np

from MNeuEventUtils.benchmarks.nexus_utils import (
    DEFAULT_HIST_MAX_TIME_NS,
    DEFAULT_HIST_MIN_TIME_NS,
    DEFAULT_HIST_N_BINS,
)

DEFAULT_TOF_MIN_US: float = DEFAULT_HIST_MIN_TIME_NS / 1000.0  # 0.0 us
DEFAULT_TOF_MAX_US: float = DEFAULT_HIST_MAX_TIME_NS / 1000.0  # 32.768 us


def create_synthetic_sim_nexus(
    filepath: Union[str, Path],
    n_spectra: int = 10,
    n_bins: int = DEFAULT_HIST_N_BINS,
    tof_min_us: float = DEFAULT_TOF_MIN_US,
    tof_max_us: float = DEFAULT_TOF_MAX_US,
    incomplete_last_bin: bool = False,
    last_bin_width_us: float = 0.008,
    n_periods: int = 1,
    event_distribution: Optional[List[Tuple[int, float]]] = None,
    inject_adjacent_pairs: bool = False,
    inject_isolated_mismatches: bool = False,
    instrument_name: str = "SIM",
    title: str = "Synthetic Simulation Run",
) -> Path:
    """
    Create a synthetic ISIS-compatible NeXus event and histogram file (SIM*1.nxs).

    Parameters
    ----------
    filepath : str or Path
        Target file path for the .nxs HDF5 file.
    n_spectra : int
        Number of detector spectra (spectrum IDs 1..n_spectra).
    n_bins : int
        Number of TOF histogram bins (default: 2048 matching MNeuEventLib).
    tof_min_us : float
        Lower TOF boundary in microseconds (default: 0.0 matching MNeuEventLib).
    tof_max_us : float
        Upper TOF boundary in microseconds (default: 32.768 matching MNeuEventLib).
    incomplete_last_bin : bool
        If True, makes the last bin narrower than preceding uniform bins.
    last_bin_width_us : float
        Width of the last bin if incomplete_last_bin is True.
    n_periods : int
        Number of periods (default: 1).
    event_distribution : Optional[List[Tuple[int, float]]]
        Explicit list of (spectrum_id, tof_us) event tuples.
        If None, generates a standard representative set of non-zero events.
    inject_adjacent_pairs : bool
        If True, injects an adjacent bin boundary shift in the counts dataset (+1 in bin k, -1 in bin k+1).
    inject_isolated_mismatches : bool
        If True, injects an isolated count difference in the counts dataset.
    instrument_name : str
        Instrument name (default: "SIM").
    title : str
        Run title.

    Returns
    -------
    Path
        Path to the generated NeXus file.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Construct TOF bin edges
    if incomplete_last_bin and n_bins > 1:
        uniform_step = (tof_max_us - tof_min_us) / n_bins
        edges = [tof_min_us + i * uniform_step for i in range(n_bins)]
        edges.append(edges[-1] + last_bin_width_us)
        tof_edges_us = np.array(edges, dtype=np.float64)
    else:
        tof_edges_us = np.linspace(tof_min_us, tof_max_us, n_bins + 1, dtype=np.float64)

    spec_idx = np.arange(1, n_spectra + 1, dtype=np.int32)

    # Generate events if not provided (ensuring non-zero counts in distinct spectra)
    if event_distribution is None:
        events: List[Tuple[int, float]] = []
        b_low = min(5, n_bins - 1)
        b_mid = min(n_bins // 4, n_bins - 2) if n_bins > 2 else 0
        b_high = min(n_bins // 2, n_bins - 2) if n_bins > 4 else b_mid

        # Put 4 events in spectrum 3 (ID 3), bin b_mid
        s_id_mid = 3 if n_spectra >= 3 else 1
        bin_mid_center = float((tof_edges_us[b_mid] + tof_edges_us[b_mid + 1]) / 2.0)
        for _ in range(4):
            events.append((s_id_mid, bin_mid_center))

        # Put 7 events in spectrum 5 (ID 5 if n_spectra >= 5 else 1), bin b_high
        s_id_high = 5 if n_spectra >= 5 else (2 if n_spectra >= 2 else 1)
        bin_high_center = float((tof_edges_us[b_high] + tof_edges_us[b_high + 1]) / 2.0)
        for _ in range(7):
            events.append((s_id_high, bin_high_center))

        # Put 2 events in spectrum 1 (ID 1), bin b_low
        bin_low_center = float((tof_edges_us[b_low] + tof_edges_us[b_low + 1]) / 2.0)
        for _ in range(2):
            events.append((1, bin_low_center))
    else:
        events = list(event_distribution)

    # Compute expected reference counts histogram
    counts_data = np.zeros((n_periods, n_spectra, n_bins), dtype=np.int32)
    spec_to_row = {int(s): i for i, s in enumerate(spec_idx)}

    for s_id, t_us in events:
        if s_id in spec_to_row:
            row = spec_to_row[s_id]
            # Find bin
            if tof_edges_us[0] <= t_us < tof_edges_us[-1]:
                b = int(np.searchsorted(tof_edges_us, t_us, side="right") - 1)
                if 0 <= b < n_bins:
                    counts_data[0, row, b] += 1

    # Injections for testing diffs
    if inject_adjacent_pairs and n_bins > 3 and n_spectra > 2:
        b_mid = min(n_bins // 4, n_bins - 2) if n_bins > 2 else 0
        row_target = 2 if n_spectra > 2 else 0
        if counts_data[0, row_target, b_mid] > 0:
            counts_data[0, row_target, b_mid] -= 1
            counts_data[0, row_target, b_mid + 1] += 1
        else:
            counts_data[0, row_target, 0] += 1
            counts_data[0, row_target, 1] -= 1

    if inject_isolated_mismatches and n_bins > 1 and n_spectra > 1:
        row_iso = min(1, n_spectra - 1)
        bin_iso = min(n_bins // 3, n_bins - 1)
        counts_data[0, row_iso, bin_iso] += 5

    ev_ids = [e[0] for e in events]
    ev_times = [e[1] for e in events]

    with h5py.File(filepath, "w") as f:
        entry = f.create_group("raw_data_1")
        entry.attrs["NX_class"] = np.bytes_("NXentry")
        entry.create_dataset("title", data=np.bytes_(title))
        entry.create_dataset("start_time", data=np.bytes_("2026-01-01T00:00:00"))
        entry.create_dataset("end_time", data=np.bytes_("2026-01-01T01:00:00"))
        entry.create_dataset("good_frames", data=np.array([1], dtype=np.int32))
        entry.create_dataset("raw_frames", data=np.array([1], dtype=np.int32))
        entry.create_dataset("definition", data=np.bytes_("NXevent_data"))
        entry.create_dataset("run_number", data=np.array([1], dtype=np.int32))
        entry.create_dataset("duration", data=np.array([100.0], dtype=np.float32))

        inst = entry.create_group("instrument")
        inst.attrs["NX_class"] = np.bytes_("NXinstrument")
        inst.create_dataset("name", data=np.bytes_(instrument_name))

        # Required ISIS groups for MNeuEventLib
        selog = entry.create_group("selog")
        selog.attrs["NX_class"] = np.bytes_("IXselog")
        framelog = entry.create_group("framelog")
        framelog.attrs["NX_class"] = np.bytes_("IXframelog")

        # detector_1 group
        det = entry.create_group("detector_1")
        det.attrs["NX_class"] = np.bytes_("NXdetector")
        det.create_dataset("spectrum_index", data=spec_idx)
        tof_ds = det.create_dataset("time_of_flight", data=tof_edges_us)
        tof_ds.attrs["units"] = np.bytes_("microsecond")
        det.create_dataset("counts", data=counts_data)
        period_idx_arr = np.arange(1, n_periods + 1, dtype=np.int32)
        det.create_dataset("period_index", data=period_idx_arr)

        # detector_1_events group
        ev_group = entry.create_group("detector_1_events")
        ev_group.attrs["NX_class"] = np.bytes_("NXevent_data")
        ev_group.create_dataset("event_id", data=np.array(ev_ids, dtype=np.uint32))
        t_ds = ev_group.create_dataset("event_time_offset", data=np.array(ev_times, dtype=np.float32))
        t_ds.attrs["units"] = np.bytes_("microsecond")
        tz_ds = ev_group.create_dataset("event_time_zero", data=np.array([0.0], dtype=np.float64))
        tz_ds.attrs["units"] = np.bytes_("second")
        tz_ds.attrs["offset"] = np.bytes_("2026-01-01T00:00:00")
        ev_group.create_dataset("event_index", data=np.array([0], dtype=np.uint64))

    return filepath

"""
Shared NeXus file inspection and binning utilities for the benchmark suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import h5py
import numpy as np

# Default binning settings matching MNeuEventLib (src/consts.rs)
DEFAULT_HIST_MIN_TIME_NS: float = 0.0
DEFAULT_HIST_MAX_TIME_NS: float = 32768.0
DEFAULT_HIST_N_BINS: int = 2048


@dataclass
class NexusBinning:
    """Resolved TOF binning and detector metadata for a NeXus event file."""

    from_detector_1: bool
    min_time_ns: float
    max_time_ns: float
    mneu_max_time_ns: float
    n_bins: int
    tof_edges_ns: Optional[np.ndarray]
    tof_unit: str
    n_spec: int
    spectrum_index: Optional[np.ndarray]
    period_index: Optional[np.ndarray]
    has_counts: bool


def normalize_time_unit(unit_raw: Union[bytes, str, np.ndarray, None], default: str = "ns") -> str:
    """Normalize a NeXus time unit attribute string to 'ns', 'us', 'ms', or 's'."""
    if unit_raw is None:
        return default
    if isinstance(unit_raw, np.ndarray):
        unit_raw = unit_raw.item() if unit_raw.ndim == 0 else unit_raw[0]
    if isinstance(unit_raw, bytes):
        unit_str = unit_raw.decode("utf-8", errors="replace")
    else:
        unit_str = str(unit_raw)
    unit_str = unit_str.strip("\x00 ").lower()

    if unit_str in ("ns", "nanosecond", "nanoseconds"):
        return "ns"
    if unit_str in ("us", "µs", "μs", "microsecond", "microseconds"):
        return "us"
    if unit_str in ("ms", "millisecond", "milliseconds"):
        return "ms"
    if unit_str in ("s", "sec", "second", "seconds"):
        return "s"
    return default


def is_last_bin_incomplete(tof_edges: Optional[np.ndarray]) -> bool:
    """
    Check if the last TOF bin in `tof_edges` is incomplete (i.e. has a narrower step
    than preceding uniform bins, such as ZOOM's 195 us final bin).
    """
    if tof_edges is None:
        return False
    edges = np.asarray(tof_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 3:
        return False
    diffs = np.diff(edges)
    return bool(
        np.allclose(diffs[:-1], diffs[0], rtol=1e-5, atol=1e-3)
        and not np.isclose(diffs[-1], diffs[0], rtol=1e-5, atol=1e-3)
    )


def unit_scale_to_ns(unit: str) -> float:
    """Return multiplier converting from `unit` to nanoseconds."""
    norm = normalize_time_unit(unit)
    if norm == "ns":
        return 1.0
    if norm == "us":
        return 1e3
    if norm == "ms":
        return 1e6
    if norm == "s":
        return 1e9
    return 1.0


KNOWN_INSTRUMENT_SPEC_COUNTS = {
    "SIM": 64,
    "SIM2": 960,
    "HIFI": 64,
    "MUSR": 64,
    "EMU": 96,
}


def probe_n_spec(filepath: Union[str, Path]) -> int:
    """Probe the number of spectra from a NeXus event file."""
    with h5py.File(filepath, "r") as f:
        entry_name = "raw_data_1" if "raw_data_1" in f else list(f.keys())[0]
        entry = f[entry_name]

        if "detector_1" in entry and "spectrum_index" in entry["detector_1"]:
            spec_idx = entry["detector_1"]["spectrum_index"][:]
            if len(spec_idx) > 0:
                return int(np.max(spec_idx)) + 1

        if "instrument" in entry and "name" in entry["instrument"]:
            inst_raw = entry["instrument"]["name"][()]
            if isinstance(inst_raw, np.ndarray):
                inst_raw = inst_raw.item() if inst_raw.ndim == 0 else inst_raw[0]
            if isinstance(inst_raw, bytes):
                inst_str = inst_raw.decode("utf-8", errors="replace").strip("\x00 ").upper()
            else:
                inst_str = str(inst_raw).strip("\x00 ").upper()

            if inst_str in KNOWN_INSTRUMENT_SPEC_COUNTS:
                return KNOWN_INSTRUMENT_SPEC_COUNTS[inst_str]

        if "detector_1_events" in entry and "event_id" in entry["detector_1_events"]:
            ids_ds = entry["detector_1_events"]["event_id"]
            n = len(ids_ds)
            if n == 0:
                return 1
            max_id = 0
            chunk = 10_000_000
            for start in range(0, n, chunk):
                stop = min(start + chunk, n)
                local_max = int(np.max(ids_ds[start:stop]))
                if local_max > max_id:
                    max_id = local_max
            return max_id + 1
    return 1


def probe_nexus_binning(
    filepath: Union[str, Path],
    n_spec: Optional[int] = None,
    n_bins: Optional[int] = None,
    min_time_ns: Optional[float] = None,
    max_time_ns: Optional[float] = None,
) -> NexusBinning:
    """
    Determine TOF binning and detector metadata for a NeXus file.

    If `<entry>/detector_1/time_of_flight` exists, binning is derived from it (honouring
    its `units` attribute). Otherwise, MNeuEventLib's default binning (0 to 32768 ns, 2048 bins)
    is used. Any explicit CLI/caller arguments override the auto-detected values.
    """
    filepath = Path(filepath)
    with h5py.File(filepath, "r") as f:
        entry_name = "raw_data_1" if "raw_data_1" in f else list(f.keys())[0]
        entry = f[entry_name]

        from_detector_1 = False
        tof_edges_ns: Optional[np.ndarray] = None
        det_min_ns = DEFAULT_HIST_MIN_TIME_NS
        det_max_ns = DEFAULT_HIST_MAX_TIME_NS
        det_mneu_max_ns = DEFAULT_HIST_MAX_TIME_NS
        det_n_bins = DEFAULT_HIST_N_BINS
        det_unit = "ns"
        spectrum_index: Optional[np.ndarray] = None
        period_index: Optional[np.ndarray] = None
        has_counts = False

        if "detector_1" in entry:
            d1 = entry["detector_1"]
            if "spectrum_index" in d1:
                spectrum_index = d1["spectrum_index"][:].astype(np.int64)
            if "period_index" in d1:
                period_index = d1["period_index"][:].astype(np.int64)
            has_counts = "counts" in d1

            if "time_of_flight" in d1:
                from_detector_1 = True
                tof_ds = d1["time_of_flight"]
                det_unit = normalize_time_unit(tof_ds.attrs.get("units"), default="us")
                scale = unit_scale_to_ns(det_unit)
                tof_edges_ns = tof_ds[:].astype(np.float64) * scale
                det_n_bins = len(tof_edges_ns) - 1
                det_min_ns = float(tof_edges_ns[0])
                det_max_ns = float(tof_edges_ns[-1])

                # MNeuEventLib supports uniform binning only; if only the final bin differs
                # (e.g. ZOOM [5, 205, ..., 99805, 100000]), align its uniform step to diffs[0].
                if det_n_bins > 1:
                    diffs = np.diff(tof_edges_ns)
                    if np.allclose(diffs[:-1], diffs[0], rtol=1e-5, atol=1e-3) and not np.isclose(
                        diffs[-1], diffs[0], rtol=1e-5, atol=1e-3
                    ):
                        det_mneu_max_ns = float(tof_edges_ns[0] + det_n_bins * diffs[0])
                    else:
                        det_mneu_max_ns = det_max_ns
                else:
                    det_mneu_max_ns = det_max_ns

    has_explicit_override = any(v is not None for v in (n_bins, min_time_ns, max_time_ns))
    if has_explicit_override:
        resolved_min = float(min_time_ns) if min_time_ns is not None else det_min_ns
        resolved_max = float(max_time_ns) if max_time_ns is not None else det_max_ns
        resolved_bins = int(n_bins) if n_bins is not None else det_n_bins
        resolved_edges = None
        resolved_mneu_max = resolved_max
    else:
        resolved_min = det_min_ns
        resolved_max = det_max_ns
        resolved_bins = det_n_bins
        resolved_edges = tof_edges_ns
        resolved_mneu_max = det_mneu_max_ns

    if n_spec is not None:
        resolved_n_spec = int(n_spec)
    elif spectrum_index is not None and len(spectrum_index) > 0:
        resolved_n_spec = int(np.max(spectrum_index)) + 1
    else:
        resolved_n_spec = probe_n_spec(filepath)

    return NexusBinning(
        from_detector_1=from_detector_1 and not has_explicit_override,
        min_time_ns=resolved_min,
        max_time_ns=resolved_max,
        mneu_max_time_ns=resolved_mneu_max,
        n_bins=resolved_bins,
        tof_edges_ns=resolved_edges,
        tof_unit=det_unit,
        n_spec=resolved_n_spec,
        spectrum_index=spectrum_index,
        period_index=period_index,
        has_counts=has_counts,
    )


def load_detector_1_counts(filepath: Union[str, Path]) -> Optional[np.ndarray]:
    """Load `<entry>/detector_1/counts` as a 3D array (n_periods, n_spec, n_bins), if present."""
    with h5py.File(filepath, "r") as f:
        entry_name = "raw_data_1" if "raw_data_1" in f else list(f.keys())[0]
        entry = f[entry_name]
        if "detector_1" not in entry or "counts" not in entry["detector_1"]:
            return None
        counts = entry["detector_1"]["counts"][:]
        if counts.ndim == 2:
            counts = counts[np.newaxis, :, :]
        return counts


def align_histogram_to_detector_1(
    hist: np.ndarray,
    target_counts: np.ndarray,
    spectrum_index: Optional[np.ndarray] = None,
    period_index: Optional[np.ndarray] = None,
    is_period_summed: bool = False,
) -> Optional[np.ndarray]:
    """
    Align a computed histogram array to match `detector_1/counts` (period and spectrum axes).

    Parameters
    ----------
    hist:
        2D `(n_spec, n_bins)` or 3D `(n_periods, n_spec, n_bins)` histogram.
    target_counts:
        3D `(n_periods_d1, n_spec_d1, n_bins)` reference array from `detector_1/counts`.
    spectrum_index:
        Optional mapping from `detector_1` spectrum rows to `detector_1_events/event_id`.
    period_index:
        Optional period indices stored in `detector_1/period_index`.
    is_period_summed:
        True for engines like Mantid `LoadEventNexus` that combine all periods into 2D.
    """
    target_periods, target_specs, target_bins = target_counts.shape

    arr = np.asarray(hist)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    elif arr.ndim != 3:
        return None

    if arr.shape[2] != target_bins:
        return None

    # Align spectra axis
    if arr.shape[1] != target_specs:
        if spectrum_index is not None and len(spectrum_index) == target_specs:
            max_idx = int(np.max(spectrum_index))
            if max_idx < arr.shape[1]:
                arr = arr[:, spectrum_index, :]
            else:
                # Handle offset indexing (e.g. Mantid workspace starting at spectrum min_idx)
                offset = max_idx - arr.shape[1] + 1
                if offset > 0 and int(np.min(spectrum_index)) >= offset:
                    arr = arr[:, spectrum_index - offset, :]
                else:
                    return None
        else:
            return None

    # Align period axis
    if is_period_summed or (target_periods > 1 and arr.shape[0] == 1):
        # Engine summed all periods into 1; compare against period-summed target
        return arr[0:1, :, :]

    if arr.shape[0] == target_periods:
        return arr

    if target_periods == 1 and arr.shape[0] > 1:
        return arr.sum(axis=0, keepdims=True)

    if period_index is not None and len(period_index) == target_periods:
        if int(np.max(period_index)) < arr.shape[0]:
            return arr[period_index, :, :]

    return None

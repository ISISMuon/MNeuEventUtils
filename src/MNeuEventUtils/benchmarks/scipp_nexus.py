"""
Scipp loader and chunked histogramming wrapper for ISIS NeXus event data.
Supports multi-period data, amplitude thresholding, sample log filtering,
and multi-threaded chunk processing with optimized discrete grouping and single-handle I/O.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Generator, Optional, Sequence, Union

import h5py
import numpy as np
import scipp as sc

try:
    from .nexus_utils import normalize_time_unit, probe_n_spec
except (ImportError, ValueError):
    from nexus_utils import normalize_time_unit, probe_n_spec


def _binary_search_rust(array: np.ndarray, start: int, stop: int, target: int) -> int:
    """Exact reproduction of MNeuEventLib's binary search on frame timestamps."""
    while stop > start + 1:
        midpoint = start + (stop - start) // 2
        mv = array[midpoint]
        if mv == target:
            return midpoint
        elif mv > target:
            stop = midpoint
        else:
            start = midpoint
    return start


def _read_scalar_or_first(ds_or_val):
    """Safely extract scalar or first element from h5py dataset or value."""
    if ds_or_val is None:
        return None
    if isinstance(ds_or_val, h5py.Dataset):
        val = ds_or_val[()]
    else:
        val = ds_or_val
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return val.item()
        if len(val) > 0:
            return val[0]
        return None
    return val


def _clean_str_attr(val: Union[bytes, str, np.ndarray, h5py.Dataset, None]) -> str:
    """Helper to convert HDF5 string attribute / dataset / scalar to standard python str."""
    val = _read_scalar_or_first(val)
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip("\x00")
    if isinstance(val, np.ndarray):
        if val.dtype.kind in ("S", "a"):
            return val.tobytes().decode("utf-8", errors="replace").strip("\x00")
        if val.ndim == 0:
            return str(val.item())
    return str(val).strip("\x00")


def _process_chunk_worker(
    buf_spec: np.ndarray,
    buf_tof: np.ndarray,
    buf_period: Optional[np.ndarray],
    spec_coords: sc.Variable,
    period_coords: Optional[sc.Variable],
    tof_edges: sc.Variable,
    tof_unit: str,
) -> Optional[sc.DataArray]:
    """Histogram a chunk using Scipp's optimized discrete grouping in C++."""
    n = len(buf_spec)
    if n == 0:
        return None

    coords = {
        "tof": sc.array(dims=["event"], values=buf_tof, unit=tof_unit),
        "spectrum": sc.array(
            dims=["event"], values=buf_spec, unit=sc.units.dimensionless
        ),
    }

    if buf_period is not None and period_coords is not None:
        coords["period"] = sc.array(
            dims=["event"], values=buf_period, unit=sc.units.dimensionless
        )
        da = sc.DataArray(
            data=sc.ones(dims=["event"], shape=[n], unit="counts", dtype="int64"),
            coords=coords,
        )
        return da.group(period_coords, spec_coords).hist(tof=tof_edges)
    else:
        da = sc.DataArray(
            data=sc.ones(dims=["event"], shape=[n], unit="counts", dtype="int64"),
            coords=coords,
        )
        return da.group(spec_coords).hist(tof=tof_edges)


class ScippNexusData:
    """
    Optimized loader for NeXus ISIS event data into Scipp,
    supporting fast streaming and parallel chunked histogramming.
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        n_spec: Optional[int] = None,
        chunk_size: int = 2_000_000,
        log_filters: Optional[Sequence[Union[tuple[str, float, float], tuple[str, str, Optional[float], Optional[float]]]]] = None,
    ):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"NeXus file not found: {self.filepath}")

        self.chunk_size = int(chunk_size)
        self._filters: dict[str, dict] = {}

        with h5py.File(self.filepath, "r") as f:
            self.entry_name = (
                "raw_data_1" if "raw_data_1" in f else list(f.keys())[0]
            )
            entry = f[self.entry_name]

            if "detector_1_events" not in entry:
                raise ValueError(
                    f"NeXus file '{self.filepath}' has no 'detector_1_events' group."
                )
            events = entry["detector_1_events"]

            self.n_events = int(events["event_id"].shape[0])
            self.n_frames = (
                int(events["event_index"].shape[0])
                if "event_index" in events
                else 0
            )

            self._event_index = (
                events["event_index"][:].astype(np.int64)
                if "event_index" in events
                else np.array([0], dtype=np.int64)
            )

            # Period mapping
            if "period_number" in events:
                periods = events["period_number"][:]
                if periods.ndim == 0:
                    self._periods = np.full(max(1, self.n_frames), int(periods), dtype=np.int32)
                elif len(periods) == self.n_frames:
                    self._periods = periods.astype(np.int32)
                elif len(periods) == self.n_events:
                    self._periods = periods.astype(np.int32)
                else:
                    self._periods = np.zeros(max(1, self.n_frames), dtype=np.int32)
            else:
                self._periods = np.zeros(max(1, self.n_frames), dtype=np.int32)

            self.n_periods = int(np.max(self._periods) + 1) if len(self._periods) > 0 else 1

            self.tof_unit = (
                normalize_time_unit(events["event_time_offset"].attrs.get("units"), default="ns")
                if "event_time_offset" in events
                else "ns"
            )

            if n_spec is not None:
                self.n_spec = int(n_spec)
            elif "detector_1" in entry and "spectrum_index" in entry["detector_1"]:
                spec_idx = entry["detector_1"]["spectrum_index"][:]
                self.n_spec = int(np.max(spec_idx)) + 1 if len(spec_idx) > 0 else 1
            else:
                self.n_spec = probe_n_spec(self.filepath)

        # Initialize log filters if passed in constructor
        if log_filters:
            for idx, item in enumerate(log_filters):
                if len(item) == 3:
                    # (log_name, lower, upper)
                    self.add_log_filter(f"filter_{idx}_{item[0]}", item[0], item[1], item[2])
                elif len(item) == 4:
                    # (filter_name, log_name, lower, upper)
                    self.add_log_filter(item[0], item[1], item[2], item[3])
        else:
            self.frame_weights = None

    @property
    def log_filters(self) -> list[tuple[str, float, float]]:
        """Return list of active numeric log filters as (log_name, lower, upper)."""
        res = []
        for filt in self._filters.values():
            if filt["type"] == "range":
                res.append((filt["log"], filt["lower"], filt["upper"]))
        return res

    def add_log_filter(
        self,
        name: str,
        log: str,
        lower: Optional[float] = None,
        upper: Optional[float] = None,
    ) -> None:
        """
        Add a numeric sample log filter to keep events where the log value is within [lower, upper].

        Parameters
        ----------
        name : str
            Identifier for this filter.
        log : str
            Sample log name in the NeXus file (e.g. 'Temperature').
        lower : float, optional
            Lower bound (inclusive). If None, -infinity is used.
        upper : float, optional
            Upper bound (inclusive). If None, +infinity is used.
        """
        if lower is None and upper is None:
            raise ValueError("At least one of lower or upper bound must be provided.")
        self._filters[name] = {
            "type": "range",
            "log": log,
            "lower": lower,
            "upper": upper,
        }
        self._recompute_frame_weights()

    def add_log_filter_above(self, name: str, log: str, lower: float) -> None:
        """Add a filter keeping events where sample log value >= lower."""
        self.add_log_filter(name=name, log=log, lower=lower, upper=None)

    def add_log_filter_below(self, name: str, log: str, upper: float) -> None:
        """Add a filter keeping events where sample log value <= upper."""
        self.add_log_filter(name=name, log=log, lower=None, upper=upper)

    def add_string_log_filter(self, name: str, log: str, value: str) -> None:
        """
        Add a string sample log filter to keep events where the log value equals value.
        """
        self._filters[name] = {
            "type": "equals",
            "log": log,
            "value": str(value),
        }
        self._recompute_frame_weights()

    def remove_log_filter(self, name: str) -> None:
        """Remove a sample log filter by name."""
        if name in self._filters:
            del self._filters[name]
            self._recompute_frame_weights()

    def clear_log_filters(self) -> None:
        """Clear all active sample log filters."""
        self._filters.clear()
        self.frame_weights = None

    def _recompute_frame_weights(self) -> None:
        """Recompute boolean mask of valid frames matching all active sample log filters."""
        if not self._filters or self.n_frames == 0:
            self.frame_weights = None
            return

        with h5py.File(self.filepath, "r") as f:
            self.frame_weights = self._compute_frame_weights(f)

    def _compute_frame_weights(self, f: h5py.File) -> Optional[np.ndarray]:
        """Compute boolean mask of valid frames matching all sample log filters."""
        if not self._filters or self.n_frames == 0:
            return None

        entry = f[self.entry_name]
        if "detector_1_events" not in entry or "event_time_zero" not in entry["detector_1_events"]:
            return None
        if "selog" not in entry:
            return None

        f_times = entry["detector_1_events"]["event_time_zero"][:]
        n_frames = len(f_times)
        if n_frames == 0:
            return None

        combined_weights = np.ones(n_frames, dtype=bool)
        run_start = f_times[0]
        run_end = f_times[-1] + 32_768_000
        selog = entry["selog"]

        for filt in self._filters.values():
            log_name = filt["log"]
            matched_key = None
            for k in selog.keys():
                if k.lower() == log_name.lower():
                    matched_key = k
                    break
            if matched_key is None or "value_log" not in selog[matched_key]:
                continue

            v_log = selog[matched_key]["value_log"]
            if "value" not in v_log or "time" not in v_log:
                continue

            raw_vals = v_log["value"][:]
            log_times = (v_log["time"][:] * 1e9).astype(np.uint64)

            starts = []
            ends = []
            in_range = False

            if filt["type"] == "range":
                lower_val = -np.inf if filt["lower"] is None else float(filt["lower"])
                upper_val = np.inf if filt["upper"] is None else float(filt["upper"])

                for i, val in enumerate(raw_vals):
                    if not in_range:
                        if lower_val <= val <= upper_val:
                            starts.append(log_times[i])
                            in_range = True
                    else:
                        if val < lower_val or val > upper_val:
                            ends.append(log_times[i - 1])
                            in_range = False
            elif filt["type"] == "equals":
                target_str = filt["value"].lower()
                for i, val in enumerate(raw_vals):
                    val_str = (val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)).lower()
                    matches = (val_str == target_str)
                    if not in_range:
                        if matches:
                            starts.append(log_times[i])
                            in_range = True
                    else:
                        if not matches:
                            ends.append(log_times[i])
                            in_range = False

            if in_range and len(log_times) > 0:
                ends.append(log_times[-1])

            log_weight = np.zeros(n_frames, dtype=bool)
            for s, e in zip(starts, ends):
                if e <= run_start or s >= run_end:
                    continue
                s_trim = max(s, run_start)
                e_trim = min(e, run_end - 1)
                s_idx = _binary_search_rust(f_times, 0, n_frames, s_trim)
                e_idx = _binary_search_rust(f_times, 0, n_frames, e_trim) + 1
                log_weight[s_idx:e_idx] = True

            combined_weights &= log_weight

        if np.all(combined_weights):
            return None
        return combined_weights

    def iter_chunks(
        self,
        chunk_size: Optional[int] = None,
        max_events: Optional[int] = None,
        min_amp: Optional[float] = None,
        tof_unit: str = "ns",
    ) -> Generator[sc.DataArray, None, None]:
        """
        Yield event chunks as Scipp DataArrays using direct HDF5 buffer reads.
        """
        size = self.chunk_size if chunk_size is None else int(chunk_size)
        total_limit = self.n_events if max_events is None else min(self.n_events, int(max_events))

        with h5py.File(self.filepath, "r") as f:
            events = f[self.entry_name]["detector_1_events"]
            ds_spec = events["event_id"]
            ds_tof = events["event_time_offset"]
            has_amp = "pulse_height" in events
            ds_amp = events["pulse_height"] if has_amp else None

            buf_spec = np.empty(size, dtype=np.int32)
            buf_tof = np.empty(size, dtype=np.float32)
            buf_amp = np.empty(size, dtype=np.float32) if has_amp else None

            for start in range(0, total_limit, size):
                end = min(start + size, total_limit)
                n = end - start

                # Direct C buffer read from HDF5
                ds_spec.read_direct(buf_spec[:n], np.s_[start:end])
                ds_tof.read_direct(buf_tof[:n], np.s_[start:end])
                if has_amp and ds_amp is not None:
                    ds_amp.read_direct(buf_amp[:n], np.s_[start:end])

                cur_spec = buf_spec[:n]
                cur_tof = buf_tof[:n]
                if tof_unit == "us":
                    cur_tof = cur_tof * 1e-3

                # Fast vectorized period mapping
                if self.n_periods > 1:
                    f0 = max(0, np.searchsorted(self._event_index, start, side="right") - 1)
                    f1 = min(len(self._event_index), np.searchsorted(self._event_index, end, side="left") + 1)
                    f_bounds = np.clip(self._event_index[f0:f1], start, end)
                    if f_bounds[-1] != end:
                        f_bounds = np.append(f_bounds, end)
                    counts = np.diff(f_bounds).astype(np.int64)
                    cur_period = np.repeat(self._periods[f0:f0+len(counts)], counts)
                else:
                    cur_period = None

                # Sample log frame filter fast-path
                if self.frame_weights is not None:
                    f0 = max(0, np.searchsorted(self._event_index, start, side="right") - 1)
                    f1 = min(len(self._event_index), np.searchsorted(self._event_index, end, side="left") + 1)
                    f_w = self.frame_weights[f0:f1]
                    if not np.all(f_w):
                        if not np.any(f_w):
                            continue
                        f_bounds = np.clip(self._event_index[f0:f1], start, end)
                        if f_bounds[-1] != end:
                            f_bounds = np.append(f_bounds, end)
                        counts = np.diff(f_bounds).astype(np.int64)
                        ev_mask = np.repeat(self.frame_weights[f0:f0+len(counts)], counts)
                        cur_spec = cur_spec[ev_mask]
                        cur_tof = cur_tof[ev_mask]
                        if cur_period is not None:
                            cur_period = cur_period[ev_mask]
                        if has_amp and buf_amp is not None:
                            cur_amp = buf_amp[:n][ev_mask]
                        else:
                            cur_amp = None
                        n = len(cur_spec)
                    else:
                        cur_amp = buf_amp[:n] if has_amp else None
                else:
                    cur_amp = buf_amp[:n] if has_amp else None

                # Minimum pulse height / amplitude filter
                if min_amp is not None and cur_amp is not None:
                    mask = cur_amp > min_amp
                    cur_spec = cur_spec[mask]
                    cur_tof = cur_tof[mask]
                    if cur_period is not None:
                        cur_period = cur_period[mask]
                    n = len(cur_spec)

                if n == 0:
                    continue

                data_var = sc.ones(dims=["event"], shape=[n], unit="counts", dtype="int64")

                coords = {
                    "tof": sc.array(dims=["event"], values=cur_tof, unit=tof_unit),
                    "spectrum": sc.array(
                        dims=["event"], values=cur_spec, unit=sc.units.dimensionless
                    ),
                }
                if cur_period is not None:
                    coords["period"] = sc.array(
                        dims=["event"], values=cur_period, unit=sc.units.dimensionless
                    )

                yield sc.DataArray(data=data_var, coords=coords)

    def histogram_in_chunks(
        self,
        tof_bins: Union[sc.Variable, int, Sequence[float]] = 2048,
        tof_range: Optional[tuple[float, float]] = (0.0, 32768.0),
        spec_bins: Optional[Union[sc.Variable, int, Sequence[int]]] = None,
        period_bins: Optional[Union[sc.Variable, int, Sequence[int]]] = None,
        min_amp: Optional[float] = None,
        chunk_size: Optional[int] = None,
        max_events: Optional[int] = None,
        workers: Optional[int] = None,
        tof_unit: str = "ns",
    ) -> sc.DataArray:
        """
        Histogram event data in chunks using optimized discrete grouping and single-handle I/O.
        """
        if isinstance(tof_bins, int):
            if tof_range is None:
                raise ValueError("tof_range must be provided when tof_bins is an integer count.")
            tof_edges = sc.linspace(
                "tof", tof_range[0], tof_range[1], tof_bins + 1, unit=tof_unit
            )
        elif isinstance(tof_bins, sc.Variable):
            tof_edges = tof_bins
        else:
            tof_edges = sc.array(dims=["tof"], values=np.asarray(tof_bins, dtype=np.float64), unit=tof_unit)

        effective_tof_unit = self.tof_unit
        if str(tof_edges.unit) != effective_tof_unit:
            tof_edges = tof_edges.to(unit=effective_tof_unit)

        # Coordinate arrays for discrete grouping
        spec_coords = sc.arange("spectrum", 0, self.n_spec, 1, unit=sc.units.dimensionless)
        if self.n_periods > 1:
            period_coords = sc.arange("period", 0, self.n_periods, 1, unit=sc.units.dimensionless)
        else:
            period_coords = None

        total_limit = self.n_events if max_events is None else min(self.n_events, int(max_events))
        
        # Adaptive chunk size selection if not explicitly specified
        if chunk_size is not None:
            size = int(chunk_size)
        else:
            if total_limit > 5_000_000:
                size = 4_000_000
            elif total_limit > 1_000_000:
                size = 2_000_000
            else:
                size = 1_000_000

        chunk_slices = [
            (s, min(s + size, total_limit))
            for s in range(0, total_limit, size)
        ]

        if not chunk_slices:
            dummy = sc.DataArray(
                data=sc.zeros(dims=["event"], shape=[0], unit="counts", dtype="int64"),
                coords={
                    "tof": sc.zeros(dims=["event"], shape=[0], unit=effective_tof_unit),
                    "spectrum": sc.zeros(
                        dims=["event"], shape=[0], unit=sc.units.dimensionless, dtype="int32"
                    ),
                },
            )
            if period_coords is not None:
                dummy.coords["period"] = sc.zeros(dims=["event"], shape=[0], unit=sc.units.dimensionless, dtype="int32")
                return dummy.group(period_coords, spec_coords).hist(tof=tof_edges)
            return dummy.group(spec_coords).hist(tof=tof_edges)

        num_workers = workers if workers is not None else min(len(chunk_slices), os.cpu_count() or 4)

        total_hist: Optional[sc.DataArray] = None

        with h5py.File(self.filepath, "r") as f:
            events = f[self.entry_name]["detector_1_events"]
            ds_spec = events["event_id"]
            ds_tof = events["event_time_offset"]
            tof_read_dtype = ds_tof.dtype if np.issubdtype(ds_tof.dtype, np.floating) else np.int64
            has_amp = "pulse_height" in events
            ds_amp = events["pulse_height"] if (has_amp and min_amp is not None) else None
            amp_read_dtype = ds_amp.dtype if (ds_amp is not None and np.issubdtype(ds_amp.dtype, np.floating)) else np.float64

            def _read_chunk(start: int, end: int):
                n = end - start
                buf_spec = np.empty(n, dtype=np.int32)
                buf_tof = np.empty(n, dtype=tof_read_dtype)
                ds_spec.read_direct(buf_spec, np.s_[start:end])
                ds_tof.read_direct(buf_tof, np.s_[start:end])

                if ds_amp is not None:
                    buf_amp = np.empty(n, dtype=amp_read_dtype)
                    ds_amp.read_direct(buf_amp, np.s_[start:end])
                else:
                    buf_amp = None

                if period_coords is not None and self.n_periods > 1:
                    f0 = max(0, np.searchsorted(self._event_index, start, side="right") - 1)
                    f1 = min(len(self._event_index), np.searchsorted(self._event_index, end, side="left") + 1)
                    f_bounds = np.clip(self._event_index[f0:f1], start, end)
                    if f_bounds[-1] != end:
                        f_bounds = np.append(f_bounds, end)
                    counts = np.diff(f_bounds).astype(np.int64)
                    buf_period = np.repeat(self._periods[f0 : f0 + len(counts)], counts)
                else:
                    buf_period = None

                if self.frame_weights is not None:
                    f0 = max(0, np.searchsorted(self._event_index, start, side="right") - 1)
                    f1 = min(len(self._event_index), np.searchsorted(self._event_index, end, side="left") + 1)
                    f_w = self.frame_weights[f0:f1]
                    if not np.all(f_w):
                        if not np.any(f_w):
                            return None
                        f_bounds = np.clip(self._event_index[f0:f1], start, end)
                        if f_bounds[-1] != end:
                            f_bounds = np.append(f_bounds, end)
                        counts = np.diff(f_bounds).astype(np.int64)
                        ev_mask = np.repeat(self.frame_weights[f0 : f0 + len(counts)], counts)
                        buf_spec = buf_spec[ev_mask]
                        buf_tof = buf_tof[ev_mask]
                        if buf_period is not None:
                            buf_period = buf_period[ev_mask]
                        if buf_amp is not None:
                            buf_amp = buf_amp[ev_mask]
                        if len(buf_spec) == 0:
                            return None

                if min_amp is not None and buf_amp is not None:
                    amp_mask = buf_amp > min_amp
                    buf_spec = buf_spec[amp_mask]
                    buf_tof = buf_tof[amp_mask]
                    if buf_period is not None:
                        buf_period = buf_period[amp_mask]
                    if len(buf_spec) == 0:
                        return None

                return buf_spec, buf_tof, buf_period

            if num_workers > 1 and len(chunk_slices) > 1:
                with ThreadPoolExecutor(max_workers=num_workers) as pool:
                    futures = []
                    for start, end in chunk_slices:
                        chunk_tuple = _read_chunk(start, end)
                        if chunk_tuple is None:
                            continue
                        buf_spec, buf_tof, buf_period = chunk_tuple
                        futures.append(
                            pool.submit(
                                _process_chunk_worker,
                                buf_spec,
                                buf_tof,
                                buf_period,
                                spec_coords,
                                period_coords,
                                tof_edges,
                                effective_tof_unit,
                            )
                        )

                    for fut in futures:
                        ch = fut.result()
                        if ch is not None:
                            if total_hist is None:
                                total_hist = ch
                            else:
                                total_hist += ch
            else:
                for start, end in chunk_slices:
                    chunk_tuple = _read_chunk(start, end)
                    if chunk_tuple is None:
                        continue
                    buf_spec, buf_tof, buf_period = chunk_tuple
                    ch = _process_chunk_worker(
                        buf_spec,
                        buf_tof,
                        buf_period,
                        spec_coords,
                        period_coords,
                        tof_edges,
                        effective_tof_unit,
                    )
                    if ch is not None:
                        if total_hist is None:
                            total_hist = ch
                        else:
                            total_hist += ch

        if total_hist is None:
            dummy = sc.DataArray(
                data=sc.zeros(dims=["event"], shape=[0], unit="counts", dtype="int64"),
                coords={
                    "tof": sc.zeros(dims=["event"], shape=[0], unit=effective_tof_unit),
                    "spectrum": sc.zeros(
                        dims=["event"], shape=[0], unit=sc.units.dimensionless, dtype="int32"
                    ),
                },
            )
            if period_coords is not None:
                dummy.coords["period"] = sc.zeros(dims=["event"], shape=[0], unit=sc.units.dimensionless, dtype="int32")
                return dummy.group(period_coords, spec_coords).hist(tof=tof_edges)
            return dummy.group(spec_coords).hist(tof=tof_edges)

        return total_hist


def run_scipp_full_workflow(
    filepath: Union[str, Path],
    n_spec: Optional[int] = None,
    chunk_size: Optional[int] = None,
    n_bins: int = 2048,
    min_time_ns: float = 0.0,
    max_time_ns: float = 32768.0,
    min_amp: Optional[float] = None,
    log_filters: Optional[list[tuple[str, float, float]]] = None,
    max_events: Optional[int] = None,
    workers: Optional[int] = None,
    tof_edges_ns: Optional[np.ndarray] = None,
) -> tuple[sc.DataArray, int, float]:
    """
    Execute full end-to-end Scipp workflow: file initialization, chunked load, and histogramming.
    """
    t0 = time.perf_counter()
    sc_data = ScippNexusData(
        filepath,
        n_spec=n_spec,
        chunk_size=chunk_size or 2_000_000,
        log_filters=log_filters,
    )
    tof_bins_arg = tof_edges_ns if tof_edges_ns is not None else n_bins
    hist = sc_data.histogram_in_chunks(
        tof_bins=tof_bins_arg,
        tof_range=(min_time_ns, max_time_ns),
        min_amp=min_amp,
        chunk_size=chunk_size,
        max_events=max_events,
        workers=workers,
        tof_unit="ns",
    )
    n_events = int(hist.sum().value)
    elapsed = time.perf_counter() - t0
    return hist, n_events, elapsed

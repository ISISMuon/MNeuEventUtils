"""
Mantid NeXus event data loading and histogramming runner.
"""

from __future__ import annotations

import gc
import glob
import os
import sys
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    import mantid
    from mantid.kernel import ConfigService
    from mantid.simpleapi import DeleteWorkspace, FilterByLogValue, LoadEventNexus, Rebin

    # Suppress verbose startup / network checks and info logging
    ConfigService.setString("CheckMantidVersion.OnStartup", "0")
    ConfigService.setString("UpdateInstrumentDefinitions.OnStartup", "0")
    ConfigService.setString("logging.loggers.root.level", "error")
    HAS_MANTID = True
except ImportError:
    HAS_MANTID = False


def ensure_sim_instrument_definition():
    """Ensure an IDF exists for 'SIM' instrument in the Mantid user directory with 0-based spectra."""
    if not HAS_MANTID:
        return
    user_inst_dir = os.path.expanduser("~") + "/AppData/Roaming/mantidproject/mantid/instrument"
    os.makedirs(user_inst_dir, exist_ok=True)
    sim_def = os.path.join(user_inst_dir, "SIM_Definition.xml")

    if not os.path.exists(sim_def):
        # Look for HIFI definition as a base template
        hifi_paths = glob.glob(
            os.path.dirname(mantid.__file__) + "/../../**/HIFI_Definition.xml",
            recursive=True,
        )
        if not hifi_paths:
            hifi_paths = glob.glob(
                sys.prefix + "/**/HIFI_Definition.xml",
                recursive=True,
            )
        if hifi_paths:
            with open(hifi_paths[0], "r") as f:
                c = f.read()
            c = c.replace('name="HIFI"', 'name="SIM"').replace("HIFI", "SIM")
            c = c.replace('start="1" end="32"', 'start="0" end="31"')
            c = c.replace('start="33" end="64"', 'start="32" end="63"')
            with open(sim_def, "w") as f:
                f.write(c)


def _edges_to_rebin_params(edges_us: np.ndarray) -> str:
    """Convert an array of TOF bin edges (in microseconds) to a Mantid Rebin Params string."""
    diffs = np.diff(edges_us)
    parts = [f"{edges_us[0]:.12g}"]
    cur_step = diffs[0]
    for i in range(1, len(diffs)):
        if not np.isclose(diffs[i], cur_step, rtol=1e-5, atol=1e-6):
            parts.append(f"{cur_step:.12g}")
            parts.append(f"{edges_us[i]:.12g}")
            cur_step = diffs[i]
    parts.append(f"{cur_step:.12g}")
    parts.append(f"{edges_us[-1]:.12g}")
    return ",".join(parts)


def run_mantid_full_workflow(
    filepath: Union[str, Path],
    n_spec: int,
    chunk_size: int = 1_000_000,
    n_bins: int = 2048,
    min_time_ns: float = 0.0,
    max_time_ns: float = 32768.0,
    min_amp: Optional[float] = None,
    log_filters: Optional[list[tuple[str, float, float]]] = None,
    tof_edges_ns: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int, float]:
    """
    Execute full end-to-end Mantid workflow: file loading, log filtering, and rebinning.
    """
    if not HAS_MANTID:
        raise ImportError("Mantid is not installed or importable in this environment.")

    ensure_sim_instrument_definition()

    t0 = time.perf_counter()
    uid = f"{time.time_ns()}_{os.getpid()}"
    ws_name = f"mantid_bench_ws_{uid}"
    binned_name = f"mantid_bench_binned_{uid}"

    try:
        ws = LoadEventNexus(
            Filename=str(filepath),
            OutputWorkspace=ws_name,
            LoadLogs=True if log_filters else False,
        )

        if log_filters:
            for name, low, high in log_filters:
                try:
                    FilterByLogValue(
                        InputWorkspace=ws_name,
                        OutputWorkspace=ws_name,
                        LogName=name,
                        MinimumValue=float(low),
                        MaximumValue=float(high),
                        TimeTolerance=0.0,
                    )
                except Exception:
                    pass

        if tof_edges_ns is not None and len(tof_edges_ns) > 1:
            params = _edges_to_rebin_params(np.asarray(tof_edges_ns, dtype=np.float64) * 1e-3)
        else:
            min_us = min_time_ns * 1e-3
            max_us = max_time_ns * 1e-3
            width_us = (max_us - min_us) / n_bins
            params = f"{min_us},{width_us},{max_us}"

        ws_binned = Rebin(
            InputWorkspace=ws_name,
            Params=params,
            OutputWorkspace=binned_name,
        )

        if hasattr(ws_binned, "getNumberOfEntries") or hasattr(ws_binned, "__len__"):
            try:
                hist = np.stack([ws_binned[i].extractY() for i in range(len(ws_binned))], axis=0)
            except (TypeError, AttributeError, IndexError):
                hist = ws_binned.extractY()
        else:
            hist = ws_binned.extractY()
        n_events = int(np.sum(hist))

    finally:
        try:
            DeleteWorkspace(ws_name)
        except Exception:
            pass
        try:
            DeleteWorkspace(binned_name)
        except Exception:
            pass
        gc.collect()

    elapsed = time.perf_counter() - t0
    return hist, n_events, elapsed

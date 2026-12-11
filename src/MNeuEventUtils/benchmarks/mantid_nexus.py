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


def _build_sim_idf(name: str, num_detectors: int) -> str:
    """Build an IDF XML string for a simulated muon instrument with 2 rings."""
    n_det_ring = num_detectors // 2
    step = 360.0 / n_det_ring

    forward_locs = []
    for i in range(n_det_ring):
        rot = -180.0 + i * step
        forward_locs.append(
            f'   <location rot="{rot:.4f}" axis-x="0.0" axis-y="0.0" axis-z="1.0" name="det{i+1:04d}"/>'
        )

    backward_locs = []
    for i in range(n_det_ring):
        rot = (180.0 - step) - i * step
        backward_locs.append(
            f'   <location rot="{rot:.4f}" axis-x="0.0" axis-y="0.0" axis-z="1.0" name="det{n_det_ring+i+1:04d}"/>'
        )

    forward_str = "\n".join(forward_locs)
    backward_str = "\n".join(backward_locs)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- For help on the notation used to specify an Instrument Definition File 
     see http://www.mantidproject.org/IDF -->
<instrument xmlns="http://www.mantidproject.org/IDF/1.0" 
            xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
            xsi:schemaLocation="http://www.mantidproject.org/IDF/1.0 http://schema.mantidproject.org/IDF/1.0/IDFSchema.xsd"
 name="{name}" valid-from="1900-01-31 23:59:59"
               valid-to="2100-01-31 23:59:59"
               last-modified="2024-01-01 00:00:00">

  <defaults>
    <length unit="meter"/>
    <angle unit="degree"/>
    <reference-frame>
      <along-beam axis="z"/>
      <pointing-up axis="y"/>
      <handedness val="right"/>
    </reference-frame>
  </defaults>

  <component type="source">
    <location z="-10.0" />
  </component>
  <type name="source" is="Source" />
  
  <component type="some-sample-holder">
    <location />
  </component>
  
  <type name="some-sample-holder" is="SamplePos">
    <cylinder id="A">
      <centre-of-bottom-base x="0.0" y="0.0" z="-0.001" />
      <axis x="0.0" y="0" z="1" /> 
      <radius val="0.02" />
      <height val="0.002" />
    </cylinder>
  </type>
    
  <component type="both-rings">
    <location x="0.0" y="0.0" z="0.0"/>
  </component>  
  
  <type name="both-rings" >
    <component type="ring-forward" idlist="ids-forward">
      <location x="0.0" y="0.0" z="0.0" name="front" /> 
     </component>
    <component type="ring-backward" idlist="ids-backward">     
      <location x="0.0" y="0.0" z="0.0" name="back" />
    </component>    
  </type>

  <type name="ring-forward">
    <component type="forward-pixel">
{forward_str}
    </component>
  </type>

  <type name="ring-backward">
    <component type="backward-pixel">
{backward_str}
    </component>
  </type>

  <type name="forward-pixel">
    <component type="pixel">
      <location x="0.0" y="0.072" z="-0.0785" rot="90" axis-x="0.0" axis-y="1.0" axis-z="0.0"/>
    </component>
  </type>

  <type name="backward-pixel">
    <component type="pixel">
      <location x="0.0" y="0.072" z="0.0785" rot="-90" axis-x="0.0" axis-y="1.0" axis-z="0.0"/>
    </component>
  </type>

  <type name="pixel" is="detector">    
    <hexahedron id="shape">
      <left-front-bottom-point x="0.0" y="-0.037" z="-0.0031"  />
      <right-front-bottom-point x="0.0" y="-0.037" z="0.0031"  />
      <left-front-top-point x="0.0" y="0.037" z="-0.0104"  />
      <right-front-top-point x="0.0" y="0.037" z="0.0104"  />
      <left-back-bottom-point x="0.005" y="-0.037" z="-0.0031"  />
      <right-back-bottom-point x="0.005" y="-0.037" z="0.0031"  />
      <left-back-top-point x="0.005" y="0.037" z="-0.0104"  />
      <right-back-top-point x="0.005" y="0.037" z="0.0104"  />
    </hexahedron>
    <algebra val="shape" />
  </type>  
 
  <idlist idname="ids-forward">
    <id start="0" end="{n_det_ring - 1}" />      
  </idlist> 
  
  <idlist idname="ids-backward"> 
    <id start="{n_det_ring}" end="{num_detectors - 1}" />      
  </idlist>   
  
</instrument>
"""


def ensure_sim_instrument_definition():
    """Ensure IDFs exist for 'SIM' (64 detectors) and 'SIM2' (960 detectors) instruments in the Mantid user directory with 0-based spectra."""
    if not HAS_MANTID:
        return
    user_inst_dir = os.path.expanduser("~") + "/AppData/Roaming/mantidproject/mantid/instrument"
    os.makedirs(user_inst_dir, exist_ok=True)

    sim_def = os.path.join(user_inst_dir, "SIM_Definition.xml")
    if not os.path.exists(sim_def):
        with open(sim_def, "w") as f:
            f.write(_build_sim_idf("SIM", 64))

    sim2_def = os.path.join(user_inst_dir, "SIM2_Definition.xml")
    if not os.path.exists(sim2_def):
        with open(sim2_def, "w") as f:
            f.write(_build_sim_idf("SIM2", 960))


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

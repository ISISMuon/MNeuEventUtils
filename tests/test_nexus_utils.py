"""
Unit tests for MNeuEventUtils.benchmarks.nexus_utils.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from MNeuEventUtils.benchmarks.nexus_utils import (
    DEFAULT_HIST_MAX_TIME_NS,
    DEFAULT_HIST_MIN_TIME_NS,
    DEFAULT_HIST_N_BINS,
    align_histogram_to_detector_1,
    is_last_bin_incomplete,
    load_detector_1_counts,
    normalize_time_unit,
    probe_n_spec,
    probe_nexus_binning,
    unit_scale_to_ns,
)
from tests.synthetic_nexus import create_synthetic_sim_nexus


class TestNexusUtils(unittest.TestCase):
    """Test suite for NeXus file probing and binning utilities."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.sim_file = Path(self.temp_dir.name) / "SIM00000001.nxs"
        # Uses default MNeuEventLib binning (2048 bins, 0 to 32.768 us / 32768 ns)
        create_synthetic_sim_nexus(
            self.sim_file,
            n_spectra=10,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_normalize_time_unit(self):
        """Test normalization of time units."""
        self.assertEqual(normalize_time_unit("us"), "us")
        self.assertEqual(normalize_time_unit("µs"), "us")
        self.assertEqual(normalize_time_unit("microsecond"), "us")
        self.assertEqual(normalize_time_unit("ns"), "ns")
        self.assertEqual(normalize_time_unit("ms"), "ms")
        self.assertEqual(normalize_time_unit("s"), "s")
        self.assertEqual(normalize_time_unit(b"microsecond"), "us")
        self.assertEqual(normalize_time_unit(None, default="ns"), "ns")

    def test_unit_scale_to_ns(self):
        """Test unit scale multipliers."""
        self.assertEqual(unit_scale_to_ns("ns"), 1.0)
        self.assertEqual(unit_scale_to_ns("us"), 1e3)
        self.assertEqual(unit_scale_to_ns("ms"), 1e6)
        self.assertEqual(unit_scale_to_ns("s"), 1e9)

    def test_is_last_bin_incomplete(self):
        """Test detection of incomplete last bin."""
        # Regular bins
        regular_edges = np.linspace(0.0, 1000.0, 11)
        self.assertFalse(is_last_bin_incomplete(regular_edges))

        # Incomplete last bin (ZOOM style: 500 bins, step 200, last bin step 195)
        edges = list(np.arange(0.0, 1000.0, 100.0))
        edges.append(edges[-1] + 50.0)  # last step is 50 instead of 100
        inc_edges = np.array(edges)
        self.assertTrue(is_last_bin_incomplete(inc_edges))

        # None or too short
        self.assertFalse(is_last_bin_incomplete(None))
        self.assertFalse(is_last_bin_incomplete(np.array([10.0, 20.0])))

    def test_probe_n_spec(self):
        """Test probing number of spectra from synthetic SIM*1.nxs file."""
        n_spec = probe_n_spec(self.sim_file)
        # 10 spectra with max ID 10 -> n_spec = 11
        self.assertEqual(n_spec, 11)

    def test_probe_nexus_binning_default_mneueventlib(self):
        """Test probing binning metadata matches MNeuEventLib default binning."""
        binning = probe_nexus_binning(self.sim_file)
        self.assertTrue(binning.from_detector_1)
        self.assertEqual(binning.n_bins, DEFAULT_HIST_N_BINS)
        self.assertAlmostEqual(binning.min_time_ns, DEFAULT_HIST_MIN_TIME_NS)
        self.assertAlmostEqual(binning.max_time_ns, DEFAULT_HIST_MAX_TIME_NS)
        self.assertTrue(binning.has_counts)
        self.assertEqual(len(binning.spectrum_index), 10)

    def test_probe_nexus_binning_with_incomplete_last_bin(self):
        """Test probe_nexus_binning aligns mneu_max_time_ns for incomplete last bin."""
        inc_file = Path(self.temp_dir.name) / "SIM_INC.nxs"
        create_synthetic_sim_nexus(
            inc_file,
            n_spectra=5,
            n_bins=10,
            tof_min_us=100.0,
            tof_max_us=500.0,
            incomplete_last_bin=True,
            last_bin_width_us=20.0,
        )
        binning = probe_nexus_binning(inc_file)
        self.assertTrue(is_last_bin_incomplete(binning.tof_edges_ns))
        # Uniform step is (500 - 100)/10 = 40 us -> 40,000 ns
        # mneu_max_time_ns should be 100,000 + 10 * 40,000 = 500,000 ns
        self.assertAlmostEqual(binning.mneu_max_time_ns, 500000.0)

    def test_load_detector_1_counts(self):
        """Test loading reference counts array and verify non-zero counts."""
        counts = load_detector_1_counts(self.sim_file)
        self.assertIsNotNone(counts)
        self.assertEqual(counts.shape, (1, 10, DEFAULT_HIST_N_BINS))
        total_counts = int(np.sum(counts))
        self.assertGreater(total_counts, 0, "Total counts in SIM*.nxs counts must be non-zero")
        self.assertEqual(total_counts, 13)

    def test_align_histogram_to_detector_1(self):
        """Test aligning a computed histogram with spectrum offset to detector_1."""
        # 11 spectra allocated (0..10), detector_1 has 10 spectra (1..10)
        mne_hist = np.zeros((11, DEFAULT_HIST_N_BINS), dtype=np.int32)
        mne_hist[3, 5] = 4
        mne_hist[5, 10] = 7

        target_counts = np.zeros((1, 10, DEFAULT_HIST_N_BINS), dtype=np.int32)
        aligned = align_histogram_to_detector_1(
            mne_hist,
            target_counts=target_counts,
            spectrum_index=np.arange(1, 11),
        )
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned.shape, (1, 10, DEFAULT_HIST_N_BINS))
        # In aligned array, index 2 corresponds to spectrum ID 3 (3 - 1)
        self.assertEqual(aligned[0, 2, 5], 4)
        self.assertEqual(aligned[0, 4, 10], 7)


if __name__ == "__main__":
    unittest.main()

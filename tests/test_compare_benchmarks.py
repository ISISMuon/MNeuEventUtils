"""Unit tests for MNeuEventUtils.benchmarks.compare_benchmarks module."""

import os
import tempfile
import unittest

from MNeuEventUtils.benchmarks.compare_benchmarks import compare_file
from tests.synthetic_nexus import create_synthetic_sim_nexus


class TestCompareBenchmarks(unittest.TestCase):
    """Test compare_benchmarks execution on synthetic SIM*.nxs files with default MNeuEventLib binning."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compare_file_on_synthetic_sim(self):
        file_path = os.path.join(self.temp_dir.name, "SIM00000001.nxs")
        # Uses default MNeuEventLib binning (2048 bins, 0 to 32768 ns)
        create_synthetic_sim_nexus(
            filepath=file_path,
            n_spectra=10,
        )

        try:
            compare_file(
                filepath=file_path,
                repeats=1,
                label="Synthetic Unfiltered",
            )
        except Exception as e:
            self.fail(f"compare_file raised an unexpected exception: {e}")


if __name__ == "__main__":
    unittest.main()

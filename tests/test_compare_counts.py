"""Unit tests for MNeuEventUtils.counts.compare_counts module."""

import os
import tempfile
import unittest
import numpy as np

from MNeuEventUtils.benchmarks.nexus_utils import (
    DEFAULT_HIST_N_BINS,
)
from MNeuEventUtils.counts.compare_counts import (
    CountsComparisonResult,
    align_histogram,
    compare_counts,
    compare_histograms,
    find_adjacent_pairs,
    find_mismatch_patterns,
    is_last_bin_incomplete,
    plot_counts_difference,
    plot_difference_bars,
    print_counts_analysis,
)
from MNeuEventUtils.counts.models import CountsComparisonResult as ModelResult
from MNeuEventUtils.counts.comparison import (
    compare_counts as comp_compare_counts,
    find_adjacent_pairs as comp_find_adjacent_pairs,
)
from MNeuEventUtils.counts.reporting import print_counts_analysis as rep_print_counts_analysis
from MNeuEventUtils.counts.plotting import plot_difference_bars as plt_plot_difference_bars
from tests.synthetic_nexus import create_synthetic_sim_nexus


class TestCompareCountsDataStructures(unittest.TestCase):
    """Test CountsComparisonResult dataclass and find_adjacent_pairs helper."""

    def test_find_adjacent_pairs(self):
        # Create a difference matrix with known patterns
        diff = np.zeros((5, 10), dtype=np.int64)

        # Spec 1: adjacent +1 and -1 (pair 1)
        diff[1, 3] = 1
        diff[1, 4] = -1

        # Spec 2: isolated +1 (unpaired)
        diff[2, 7] = 1

        # Spec 3: adjacent +2 and -2 (pair 2)
        diff[3, 1] = 2
        diff[3, 2] = -2

        # Spec 4: separated +1 and -1 (not adjacent, both unpaired)
        diff[4, 0] = 1
        diff[4, 5] = -1

        pairs, paired, unpaired = find_adjacent_pairs(diff)

        self.assertEqual(len(pairs), 2)
        # Spec 1 pair
        self.assertEqual(pairs[0]["spectrum"], 1)
        self.assertEqual(pairs[0]["bin_left"], 3)
        self.assertEqual(pairs[0]["bin_right"], 4)
        self.assertEqual(pairs[0]["diff_left"], 1)
        self.assertEqual(pairs[0]["diff_right"], -1)

        # Spec 3 pair
        self.assertEqual(pairs[1]["spectrum"], 3)
        self.assertEqual(pairs[1]["diff_left"], 2)
        self.assertEqual(pairs[1]["diff_right"], -2)

        # Paired bins: 4 bins total (2 from spec 1, 2 from spec 3)
        self.assertEqual(paired, 4)

        # Unpaired bins: 1 from spec 2, 2 from spec 4 = 3 bins
        self.assertEqual(unpaired, 3)

    def test_find_mismatch_patterns(self):
        """Test pattern detection with both pairs and triplets."""
        diff = np.zeros((6, 20), dtype=np.int64)

        # Spec 0: adjacent pair [+1, -1]
        diff[0, 2] = 1
        diff[0, 3] = -1

        # Spec 1: 3-bin triplet [-1, +2, -1]
        diff[1, 5] = -1
        diff[1, 6] = 2
        diff[1, 7] = -1

        # Spec 2: 3-bin triplet with 0 in middle [+1, 0, -1]
        diff[2, 10] = 1
        diff[2, 11] = 0
        diff[2, 12] = -1

        # Spec 3: isolated mismatch [+1]
        diff[3, 8] = 1

        pairs, triplets, paired, triplet_bins, unpaired = find_mismatch_patterns(diff)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["spectrum"], 0)
        self.assertEqual(paired, 2)

        self.assertEqual(len(triplets), 2)
        # Triplet on spec 1
        self.assertEqual(triplets[0]["spectrum"], 1)
        self.assertEqual(triplets[0]["bins"], (5, 6, 7))
        self.assertEqual(triplets[0]["diffs"], (-1, 2, -1))
        self.assertEqual(triplets[0]["non_zero_bins"], 3)

        # Triplet on spec 2
        self.assertEqual(triplets[1]["spectrum"], 2)
        self.assertEqual(triplets[1]["bins"], (10, 11, 12))
        self.assertEqual(triplets[1]["diffs"], (1, 0, -1))
        self.assertEqual(triplets[1]["non_zero_bins"], 2)

        self.assertEqual(triplet_bins, 5)  # 3 from spec 1 + 2 from spec 2
        self.assertEqual(unpaired, 1)  # 1 from spec 3

    def test_modular_imports_and_aliases(self):
        """Test that modular subpackages export the expected classes and functions identically."""
        self.assertIs(CountsComparisonResult, ModelResult)
        self.assertIs(compare_counts, comp_compare_counts)
        self.assertIs(find_adjacent_pairs, comp_find_adjacent_pairs)
        self.assertIs(print_counts_analysis, rep_print_counts_analysis)
        self.assertIs(plot_difference_bars, plt_plot_difference_bars)
        self.assertIs(plot_counts_difference, plot_difference_bars)

    def test_align_histogram_compat(self):
        """Test align_histogram backward-compatible alias."""
        hist = np.ones((10, 20), dtype=np.int64)
        target = np.ones((1, 10, 20), dtype=np.int64)
        aligned = align_histogram(hist, target)
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned.shape, (1, 10, 20))


class TestCompareCountsSynthetic(unittest.TestCase):
    """Test compare_counts with synthetic arrays."""

    def test_compare_counts_exact(self):
        arr = np.random.randint(1, 50, size=(10, 50), dtype=np.int64)
        res = compare_counts(arr, arr)
        self.assertTrue(res.match)
        self.assertGreater(res.actual_total, 0, "Actual total counts must be non-zero")
        self.assertGreater(res.reference_total, 0, "Reference total counts must be non-zero")
        self.assertEqual(res.actual_total, res.reference_total)
        self.assertEqual(res.total_abs_diff, 0)
        self.assertEqual(res.max_abs_diff, 0)
        self.assertEqual(res.mismatched_bins, 0)
        self.assertEqual(res.unpaired_bins, 0)
        self.assertEqual(res.adjacent_pairs, 0)

    def test_compare_counts_with_adjacent_shift(self):
        ref = np.zeros((4, 20), dtype=np.int64)
        test = np.zeros((4, 20), dtype=np.int64)

        # Shift one count across bin boundary in spectrum 0
        ref[0, 5] = 10
        ref[0, 6] = 5
        test[0, 5] = 9
        test[0, 6] = 6

        res = compare_counts(test, ref)
        self.assertFalse(res.match)
        self.assertGreater(res.actual_total, 0, "Actual total counts must be non-zero")
        self.assertGreater(res.reference_total, 0, "Reference total counts must be non-zero")
        self.assertEqual(res.actual_total, 15)
        self.assertEqual(res.reference_total, 15)
        self.assertEqual(res.net_count_diff, 0)  # Total sum preserved
        self.assertEqual(res.total_abs_diff, 2)
        self.assertEqual(res.mismatched_bins, 2)
        self.assertEqual(res.adjacent_pairs, 1)
        self.assertEqual(res.paired_bins, 2)
        self.assertEqual(res.unpaired_bins, 0)

    def test_compare_counts_with_unpaired_mismatch(self):
        ref = np.zeros((4, 20), dtype=np.int64)
        test = np.zeros((4, 20), dtype=np.int64)

        # Non-zero baseline counts + add an extra count in test array
        ref[0, 2] = 5
        test[0, 2] = 5
        test[1, 10] = 1

        res = compare_counts(test, ref)
        self.assertFalse(res.match)
        self.assertGreater(res.actual_total, 0, "Actual total counts must be non-zero")
        self.assertGreater(res.reference_total, 0, "Reference total counts must be non-zero")
        self.assertEqual(res.actual_total, 6)
        self.assertEqual(res.reference_total, 5)
        self.assertEqual(res.net_count_diff, 1)
        self.assertEqual(res.total_abs_diff, 1)
        self.assertEqual(res.mismatched_bins, 1)
        self.assertEqual(res.adjacent_pairs, 0)
        self.assertEqual(res.paired_bins, 0)
        self.assertEqual(res.triplets, 0)
        self.assertEqual(res.triplet_bins, 0)
        self.assertEqual(res.unpaired_bins, 1)

    def test_compare_counts_with_triplet_shift(self):
        ref = np.zeros((4, 20), dtype=np.int64)
        test = np.zeros((4, 20), dtype=np.int64)

        # Baseline counts
        ref[0, 5] = 10
        ref[0, 6] = 20
        ref[0, 7] = 10
        test[0, 5] = 9
        test[0, 6] = 22
        test[0, 7] = 9

        res = compare_counts(test, ref)
        self.assertFalse(res.match)
        self.assertEqual(res.actual_total, 40)
        self.assertEqual(res.reference_total, 40)
        self.assertEqual(res.net_count_diff, 0)
        self.assertEqual(res.total_abs_diff, 4)
        self.assertEqual(res.mismatched_bins, 3)
        self.assertEqual(res.adjacent_pairs, 0)
        self.assertEqual(res.triplets, 1)
        self.assertEqual(res.triplet_bins, 3)
        self.assertEqual(res.unpaired_bins, 0)
        self.assertEqual(len(res.triplets_list), 1)
        self.assertEqual(res.triplets_list[0]["diffs"], (-1, 2, -1))


class TestCompareHistogramsEndToEnd(unittest.TestCase):
    """Test compare_histograms using generated synthetic SIM*.nxs files with default MNeuEventLib bins."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compare_histograms_exact_synthetic(self):
        file_path = os.path.join(self.temp_dir.name, "SIM00000001.nxs")
        # Uses default MNeuEventLib binning (2048 bins, 0 to 32768 ns)
        create_synthetic_sim_nexus(
            filepath=file_path,
            n_spectra=10,
            inject_adjacent_pairs=False,
            inject_isolated_mismatches=False,
        )

        res = compare_histograms(
            filename=file_path,
        )

        self.assertIsNotNone(res)
        self.assertTrue(res.match)
        self.assertGreater(res.actual_total, 0, "Actual histogram total must be non-zero")
        self.assertGreater(res.reference_total, 0, "Reference detector_1/counts total must be non-zero")
        self.assertEqual(res.actual_total, res.reference_total)
        self.assertEqual(res.total_abs_diff, 0)
        self.assertEqual(res.mismatched_bins, 0)
        self.assertEqual(res.unpaired_bins, 0)
        self.assertEqual(res.adjacent_pairs, 0)

    def test_compare_histograms_with_shifts_and_isolated(self):
        file_path = os.path.join(self.temp_dir.name, "SIM00000002.nxs")
        # Uses default MNeuEventLib binning (2048 bins, 0 to 32768 ns)
        create_synthetic_sim_nexus(
            filepath=file_path,
            n_spectra=20,
            inject_adjacent_pairs=True,
            inject_isolated_mismatches=True,
        )

        res = compare_histograms(
            filename=file_path,
        )

        self.assertIsNotNone(res)
        self.assertFalse(res.match)
        self.assertGreater(res.actual_total, 0, "Actual histogram total must be non-zero")
        self.assertGreater(res.reference_total, 0, "Reference detector_1/counts total must be non-zero")
        self.assertGreater(res.mismatched_bins, 0)
        self.assertGreater(res.adjacent_pairs, 0)
        self.assertGreater(res.unpaired_bins, 0)

    def test_plot_difference_bars_separate_panels(self):
        """Verify bar chart generation with separate panels for pairs, triplets, and isolated mismatches."""
        # 1. Exact match case
        diff_exact = np.zeros((10, 50), dtype=np.int64)
        out_exact = os.path.join(self.temp_dir.name, "diff_exact.png")
        plot_difference_bars(
            result_or_diff=diff_exact,
            title="Exact Match Test",
            save_path=out_exact,
            show=False,
        )
        self.assertTrue(os.path.exists(out_exact))
        self.assertGreater(os.path.getsize(out_exact), 1000)

        # 2. Only pairs case
        diff_pairs = np.zeros((10, 50), dtype=np.int64)
        diff_pairs[1, 5] = 1
        diff_pairs[1, 6] = -1
        diff_pairs[2, 10] = -2
        diff_pairs[2, 11] = 2
        out_pairs = os.path.join(self.temp_dir.name, "diff_only_pairs.png")
        plot_difference_bars(
            result_or_diff=diff_pairs,
            title="Pairs Only Test",
            save_path=out_pairs,
            show=False,
        )
        self.assertTrue(os.path.exists(out_pairs))
        self.assertGreater(os.path.getsize(out_pairs), 1000)

        # 3. Only triplets case
        diff_triplets = np.zeros((10, 50), dtype=np.int64)
        diff_triplets[3, 20] = -1
        diff_triplets[3, 21] = 2
        diff_triplets[3, 22] = -1
        out_triplets = os.path.join(self.temp_dir.name, "diff_only_triplets.png")
        plot_difference_bars(
            result_or_diff=diff_triplets,
            title="Triplets Only Test",
            save_path=out_triplets,
            show=False,
        )
        self.assertTrue(os.path.exists(out_triplets))
        self.assertGreater(os.path.getsize(out_triplets), 1000)

        # 4. Both pairs and triplets case (dedicated stacked panels)
        diff_both = np.zeros((20, DEFAULT_HIST_N_BINS), dtype=np.int64)
        # Adjacent pair
        diff_both[5, 100] = 1
        diff_both[5, 101] = -1
        # Triplet
        diff_both[8, 200] = -1
        diff_both[8, 201] = 2
        diff_both[8, 202] = -1
        # Isolated
        diff_both[12, 500] = 2

        out_both = os.path.join(self.temp_dir.name, "diff_both_panels.png")
        plot_difference_bars(
            result_or_diff=diff_both,
            title="Test Separate Panels (Pairs + Triplets)",
            save_path=out_both,
            max_clusters=25,
            show=False,
        )
        self.assertTrue(os.path.exists(out_both))
        self.assertGreater(os.path.getsize(out_both), 1000)

        # 5. Result object with .plot() and .plot_bars()
        res = compare_counts(diff_both, np.zeros_like(diff_both))
        out_res = os.path.join(self.temp_dir.name, "diff_model_plot.png")
        res.plot(save_path=out_res, show=False)
        self.assertTrue(os.path.exists(out_res))
        self.assertGreater(os.path.getsize(out_res), 1000)

        # 6. Large number of clusters (> max_clusters, multi-row sample panels)
        many_diff = np.zeros((50, 100), dtype=np.int64)
        for s in range(35):
            many_diff[s, s * 2] = 1
            many_diff[s, s * 2 + 1] = -1
        out_multi_bars = os.path.join(self.temp_dir.name, "diff_multi_bars.png")
        plot_difference_bars(
            result_or_diff=many_diff,
            title="Test Multi Panel Bar Chart",
            save_path=out_multi_bars,
            max_clusters=10,
            show=False,
        )
        self.assertTrue(os.path.exists(out_multi_bars))
        self.assertGreater(os.path.getsize(out_multi_bars), 1000)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for MNeuEventUtils.benchmarks.compare_benchmarks module."""

import os
import tempfile
import unittest

from MNeuEventUtils.benchmarks.compare_benchmarks import (
    compare_file,
    format_latex_cell,
    generate_latex_table,
    main as bench_main,
    measure_startup_times,
    print_startup_summary,
    save_latex_table,
)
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

        res = compare_file(
            filepath=file_path,
            repeats=1,
            label="Synthetic Unfiltered",
        )
        self.assertIsInstance(res, dict)
        self.assertIn("mneu", res)
        self.assertIn("mantid", res)
        self.assertIn("scipp", res)

    def test_compare_file_with_include_startup(self):
        file_path = os.path.join(self.temp_dir.name, "SIM00000001.nxs")
        create_synthetic_sim_nexus(
            filepath=file_path,
            n_spectra=10,
        )

        dummy_startup = {
            "MNeuEventLib": {"available": True, "time_s": 0.005, "time_ms": 5.0, "status": "Available"},
            "Mantid": {"available": True, "time_s": 1.0, "time_ms": 1000.0, "status": "Available"},
            "Scipp": {"available": True, "time_s": 0.1, "time_ms": 100.0, "status": "Available"},
        }

        res_without = compare_file(
            filepath=file_path,
            repeats=1,
            include_startup=False,
        )
        res_with = compare_file(
            filepath=file_path,
            repeats=1,
            include_startup=True,
            startup_times=dummy_startup,
        )

        self.assertTrue(res_with["include_startup"])
        if res_without["mneu"]["available"]:
            self.assertGreater(res_with["mneu"]["mean_ms"], res_without["mneu"]["mean_ms"])
            self.assertEqual(res_with["mneu"]["startup_ms"], 5.0)

    def test_format_latex_cell(self):
        # Available
        cell_ms = format_latex_cell({"available": True, "mean_ms": 12.34, "mean_s": 0.01234, "throughput": 5.67})
        self.assertEqual(cell_ms, "12.34 (5.67)")

        # Available with larger value
        cell_s = format_latex_cell({"available": True, "mean_ms": 1234.56, "mean_s": 1.23456, "throughput": 10.50})
        self.assertEqual(cell_s, "1234.56 (10.50)")

        # Unavailable
        cell_unavail = format_latex_cell({"available": False})
        self.assertEqual(cell_unavail, "--")

        # None
        cell_none = format_latex_cell(None)
        self.assertEqual(cell_none, "--")

    def test_generate_and_save_latex_table(self):
        sample_results = [
            {
                "file": "/path/to/SIM_00000001.nxs",
                "filename": "SIM_00000001.nxs",
                "mode": "Unfiltered",
                "mneu": {"available": True, "mean_ms": 7.50, "mean_s": 0.0075, "throughput": 15.20},
                "mantid": {"available": True, "mean_ms": 265.00, "mean_s": 0.265, "throughput": 0.43},
                "scipp": {"available": True, "mean_ms": 4.50, "mean_s": 0.0045, "throughput": 25.30},
            },
            {
                "file": "/path/to/POLREF_00043701.nxs",
                "filename": "POLREF_00043701.nxs",
                "mode": "Unfiltered",
                "mneu": {"available": True, "mean_ms": 1500.0, "mean_s": 1.50, "throughput": 8.00},
                "mantid": {"available": False},
                "scipp": {"available": True, "mean_ms": 2100.0, "mean_s": 2.10, "throughput": 5.71},
            },
        ]

        tex_table = generate_latex_table(sample_results)
        self.assertIn(r"\begin{table}", tex_table)
        self.assertIn(r"\begin{tabular}{|l|r|r|r|}", tex_table)
        self.assertIn(r"\textbf{File Name} & \textbf{MNeuEventLib [ms (Mev/s)]} & \textbf{Mantid [ms (Mev/s)]} & \textbf{Scipp [ms (Mev/s)]} \\", tex_table)
        self.assertIn(r"SIM\_00000001.nxs & 7.50 (15.20) & 265.00 (0.43) & 4.50 (25.30) \\", tex_table)
        self.assertIn(r"POLREF\_00043701.nxs & 1500.00 (8.00) & -- & 2100.00 (5.71) \\", tex_table)
        self.assertIn(r"\end{table}", tex_table)

        out_tex = os.path.join(self.temp_dir.name, "summary.tex")
        save_latex_table(sample_results, out_tex)
        self.assertTrue(os.path.exists(out_tex))
        with open(out_tex, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertEqual(content, tex_table)

    def test_measure_startup_times_and_summary(self):
        startup_times = measure_startup_times(timeout_s=10.0)
        self.assertIsInstance(startup_times, dict)
        self.assertIn("MNeuEventLib", startup_times)
        self.assertIn("Mantid", startup_times)
        self.assertIn("Scipp", startup_times)
        for pkg, data in startup_times.items():
            self.assertIn("available", data)
            self.assertIn("status", data)

        # Ensure print_startup_summary runs without error
        print_startup_summary(startup_times)

    def test_compare_benchmarks_cli_latex(self):
        file_path = os.path.join(self.temp_dir.name, "SIM00000001.nxs")
        create_synthetic_sim_nexus(
            filepath=file_path,
            n_spectra=10,
        )
        out_tex = os.path.join(self.temp_dir.name, "bench_summary.tex")
        bench_main([file_path, "--repeats", "1", "--latex-table", out_tex, "--include-startup"])
        self.assertTrue(os.path.exists(out_tex))
        with open(out_tex, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn(r"\begin{tabular}{|l|r|r|r|}", content)
        self.assertIn(r"\textbf{File Name} & \textbf{MNeuEventLib [ms (Mev/s)]} & \textbf{Mantid [ms (Mev/s)]} & \textbf{Scipp [ms (Mev/s)]} \\", content)
        self.assertIn("SIM00000001.nxs", content)


if __name__ == "__main__":
    unittest.main()

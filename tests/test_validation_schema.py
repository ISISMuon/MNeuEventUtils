"""Unit tests for MNeuEventUtils.validation schema checking modules."""

import os
import tempfile
import unittest
import h5py

from MNeuEventUtils.validation.nxdl_schema_parser import (
    NXDLSchemaParser,
    get_default_xml_path,
)
from MNeuEventUtils.validation.nexus_schema_comparator import NeXusSchemaComparator
from MNeuEventUtils.validation.check_nexus_schema import compare_nexus_to_xml


class TestNXDLSchemaParser(unittest.TestCase):
    """Test NXDL schema parsing against packaged NXmuonTDh.nxdl.xml."""

    def test_default_xml_exists(self):
        xml_path = get_default_xml_path()
        self.assertTrue(os.path.exists(xml_path))

    def test_parse_schema(self):
        xml_path = get_default_xml_path()
        parser = NXDLSchemaParser(xml_path)

        self.assertIsNotNone(parser.entry_spec)
        self.assertEqual(parser.entry_spec.get("type"), "NXentry")
        self.assertIn("groups", parser.entry_spec)
        self.assertIn("instrument", parser.entry_spec["groups"])


class TestNeXusSchemaComparator(unittest.TestCase):
    """Test comparing NeXus HDF5 files against NXDL schema."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.xml_path = get_default_xml_path()
        self.parser = NXDLSchemaParser(self.xml_path)
        self.comparator = NeXusSchemaComparator(self.parser)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_empty_hdf5_reports_missing_entry(self):
        h5_path = os.path.join(self.temp_dir.name, "empty.nxs")
        with h5py.File(h5_path, "w") as f:
            pass  # completely empty

        missing = compare_nexus_to_xml(h5_path, self.xml_path)
        self.assertIn("missing_groups", missing)
        self.assertIn("raw_data_1", missing["missing_groups"])

    def test_partial_hdf5_structure(self):
        h5_path = os.path.join(self.temp_dir.name, "partial.nxs")
        with h5py.File(h5_path, "w") as f:
            raw = f.create_group("raw_data_1")
            raw.attrs["NX_class"] = "NXentry"
            raw.create_dataset("title", data="Test Run")
            # Create data group
            data = raw.create_group("data")
            data.attrs["NX_class"] = "NXdata"
            data.create_dataset("counts", data=[1, 2, 3])

        with h5py.File(h5_path, "r") as f:
            missing = self.comparator.compare(f)

        # raw_data_1 was found, so it should be evaluated
        self.assertIn("raw_data_1", missing)


if __name__ == "__main__":
    unittest.main()

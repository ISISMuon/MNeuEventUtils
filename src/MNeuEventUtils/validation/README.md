# NeXus Schema Validation

Tools for validating output histogram NeXus (HDF5) files against an NXDL XML schema definition (defaulting to the packaged `NXmuonTDh.nxdl.xml`).

## What It Checks

- Identifies missing required groups, datasets, and attributes defined in the XML schema.
- Validates dataset data types against NeXus schema type definitions (`NX_INT`, `NX_FLOAT`, `NX_CHAR`, etc.).
- Validates attribute values and units against expected schema enumerations.
- Outputs a structured JSON hierarchy preserving parent container groups for any missing or invalid metadata.
- Ignores optional schema elements when they are absent, and prints any unexpected groups, datasets, or attributes found in the HDF5 file.

## Running the Check (CLI)

You can run `check_nexus_schema.py` directly or as a module:

```bash
python -m MNeuEventUtils.validation.check_nexus_schema <hdf5_file> [xml_file] [--json-out <output_path>]
```

Or directly by path:

```bash
python src/MNeuEventUtils/validation/check_nexus_schema.py <hdf5_file> [xml_file] [--json-out <output_path>]
```

### Arguments

- `hdf5_file` (required): Path to the output NeXus/HDF5 histogram file.
- `xml_file` (optional): Path to a custom NXDL XML schema file. Defaults to `NXmuonTDh.nxdl.xml` in the `validation` directory.
- `--json-out`, `-o` (optional): Path to write the structured missing-metadata JSON output to a file.

## Examples

### 1. Validate against the default schema

```bash
python -m MNeuEventUtils.validation.check_nexus_schema path/to/output.nxs
```

### 2. Validate against a custom NXDL XML schema

```bash
python -m MNeuEventUtils.validation.check_nexus_schema path/to/output.nxs path/to/custom.nxdl.xml
```

### 3. Save the JSON report to a file

```bash
python -m MNeuEventUtils.validation.check_nexus_schema path/to/output.nxs --json-out missing_metadata.json
```

## Using from Python

```python
from MNeuEventUtils.validation.check_nexus_schema import compare_nexus_to_xml

# Uses the default NXmuonTDh.nxdl.xml schema
missing = compare_nexus_to_xml("path/to/output.nxs")

# Or specify a custom XML schema
missing = compare_nexus_to_xml("path/to/output.nxs", xml_path="path/to/custom.nxdl.xml")
```

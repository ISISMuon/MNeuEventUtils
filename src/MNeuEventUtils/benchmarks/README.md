# NeXus Event Benchmarks

Benchmarking suite for comparing `MNeuEventLib`, `Scipp`, and `Mantid` on NeXus event datasets.

## Scripts

- `compare_benchmarks.py`: Runs and compares all available engines (`MNeuEventLib`, `Scipp`, `Mantid`) on the same NeXus files, reporting timings and speedups.
- `bench_mneueventlib.py`: Standalone benchmark for `MNeuEventLib`.
- `bench_scipp.py`: Standalone benchmark for `Scipp`.
- `bench_mantid.py`: Standalone benchmark for `Mantid`.

## Running the Comparison Benchmark

```bash
python -m MNeuEventUtils.benchmarks.compare_benchmarks [files ...] [options]
```

Or directly by path:

```bash
python src/MNeuEventUtils/benchmarks/compare_benchmarks.py [files ...] [options]
```

### Common Options

- `files`: NeXus files or glob patterns to process (default: `SIM*1.nxs`).
- `--n-spec <int>`: Number of spectra (default: auto-probed from file).
- `--chunk-size <int>`: Chunk size for processing (default: `1000000`).
- `--bins <int>`: Number of TOF histogram bins (default: from `detector_1/time_of_flight` or `2048`).
- `--min-time <float>`: Minimum TOF in ns (default: from `detector_1/time_of_flight` or `0.0`).
- `--max-time <float>`: Maximum TOF in ns (default: from `detector_1/time_of_flight` or `32768.0`).
- `--min-amp <float>`: Optional minimum pulse amplitude threshold.
- `--filter-temp`: Include a test pass with a Temperature log filter in `[0, 45]`.
- `--both-modes`: Run both Unfiltered and Temperature `[0, 45]` Filtered comparisons.
- `--repeats <int>`: Number of benchmark repetitions (default: `5`).
- `--workers <int>`: Worker threads/processes for Scipp chunking.

## Examples

### 1. Run comparison on default files (`SIM*1.nxs`)

```bash
python -m MNeuEventUtils.benchmarks.compare_benchmarks
```

### 2. Benchmark specific NeXus files with custom repetitions and chunk size

```bash
python -m MNeuEventUtils.benchmarks.compare_benchmarks path/to/data_*.nxs --repeats 3 --chunk-size 500000
```

### 3. Run both unfiltered and temperature-filtered comparisons

```bash
python -m MNeuEventUtils.benchmarks.compare_benchmarks path/to/data.nxs --both-modes
```

### 4. Run a single-engine benchmark

```bash
python -m MNeuEventUtils.benchmarks.bench_mneueventlib path/to/data.nxs --repeats 5
python -m MNeuEventUtils.benchmarks.bench_scipp path/to/data.nxs --repeats 5
python -m MNeuEventUtils.benchmarks.bench_mantid path/to/data.nxs --repeats 5
```

### Testing Mantid

To run mantid its best to create a fresh conda environment using

```bash
mamba create -n mantid_env -c mantid mantid
```

This will create a `mantid_env` in conda. You can then install Scipp via `pip`. MNeuEventLib can be installed using either `pip` or from source.

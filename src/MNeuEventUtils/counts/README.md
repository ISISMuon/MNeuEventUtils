# NeXus Histogram Count Verification and Comparison Tools

Tools for detailed verification and statistical comparison of event-reduced histograms against NeXus `detector_1/counts` metadata and between reduction engines.

---

## Features

- **Detailed Per-Bin Verification**: Calculates total bins, exact matches, mismatch percentages, total absolute count differences, net count difference, and maximum single-bin difference.
- **Difference Distribution & Outlier Tracking**: Summarizes the distribution of absolute differences across mismatched bins and reports the top 5 largest percentage difference locations (detector spectrum ID and TOF bin).
- **Incomplete Last-Bin Handling**: Automatically detects when the final TOF bin in `detector_1/time_of_flight` has a narrower width than preceding bins (e.g. ZOOM's 195 µs final bin). The incomplete last bin is excluded only when comparing against the count data from the file (`detector_1/counts`), while cross-engine comparisons evaluate all bins.
- **Spectrum & Multi-Period Alignment**: Automatically maps spectrum IDs (`detector_1/spectrum_index`), handles offset spectrum numbering (e.g., Mantid workspaces starting at non-zero detector IDs), and aligns multi-period slices or period-summed workspaces.
- **Matplotlib Difference Contour Plotting**: Visualizes count differences across all spectrum rows and TOF bins:
  - **X-axis**: TOF bin number ($0 \dots N_{\text{bins}}-1$) matching the histogram binning.
  - **Y-axis**: Spectrum number (using detector spectrum ID mapping).
  - **Z-axis**: Signed count difference ($Z = \text{Events} - \text{Counts metadata}$), where positive values indicate more events than counts metadata and negative values indicate fewer.
  - **Levels**: Automatically calculates min and max differences ($\Delta_{\min}, \Delta_{\max}$) and computes at least 10 evenly spaced contour levels between them (customizable by user).
  - **Colormap**: Zero-centered diverging colormap (`coolwarm` by default with `TwoSlopeNorm` or `Normalize`).

---

## CLI Usage

Run the verification tool on one or more NeXus files:

```bash
python -m MNeuEventUtils.counts.compare_counts [files ...] [options]
```

Or by script path:

```bash
python src/MNeuEventUtils/counts/compare_counts.py [files ...] [options]
```

### CLI Arguments

| Option | Description |
| :--- | :--- |
| `files` | One or more NeXus file paths or glob patterns (e.g. `../benchmark/polref/*.nxs`). |
| `--plot` | Display an interactive matplotlib contour plot of count differences ($Z = \text{Events} - \text{Counts}$). |
| `--save-plot <path>` | Save the matplotlib contour plot directly to an image file (e.g. `diff_contour.png`). |
| `--plot-period <idx>` | Period index to plot for multi-period datasets (default: `0`). |
| `--plot-levels <N>` | Number of contour levels between min and max diff (default: `10`, minimum: `10`). |
| `--plot-cmap <name>` | Matplotlib colormap name for contour plot (default: `coolwarm`). |
| `--marker-size <size>` | Scatter marker size for highlighted mismatched bins (default: `45.0`). |
| `--no-annotations` | Disable callout text annotations pointing to adjacent mismatched pairs on the plot. |
| `--no-pair-details` | Disable the lower detail panel that breaks down individual adjacent bin pairs. |
| `--both-cases` | If the last bin is incomplete, print reports for both Case 1 (excluding last bin) and Case 2 (all bins). |
| `--all-bins` | Force comparing all bins without excluding an incomplete last bin. |
| `--exclude-last-bin` | Force excluding the last bin from comparison. |
| `--n-spec <int>` | Number of spectra to allocate (default: inferred from `detector_1/spectrum_index` or NeXus metadata). |

---

## Examples

### 1. In-depth count comparison on a NeXus file

```bash
python -m MNeuEventUtils.counts.compare_counts ../benchmark/polref/POLREF00043701.nxs
```

Example output:
```text
======================================================================
 CASE 1: IGNORING LAST BIN (Bins 0..4998, TOF 5000.0 to 99985000.0)
======================================================================
Total bins evaluated:                     3,209,358
MNeuEventLib               total counts: 78,672
NeXus                      total counts: 78,672
Net count difference (MNe - NeX):   +0
Total absolute difference:                22
Exact matching bins:                      3,209,336 / 3,209,358 (99.99931%)
Mismatched bins:                          22 (0.00069%)
  Adjacent paired bins (±1 boundary):     22 (11 pairs)
  Unpaired / isolated mismatched bins:    0
Max absolute difference in a single bin:  1 count(s)
Max individual bin % difference (nex > 0):100.00%
Max individual bin % diff (either > 0):   100.00%

Absolute difference distribution among mismatched bins:
  |diff| =  1:     22 bins

Top 5 largest % differences (relative to NeXus):
  Det #  636, TOF bin #3485: MNe= 0, NeX= 1, diff=-1, pct_diff=100.00%
  Det #  285, TOF bin #2982: MNe= 2, NeX= 1, diff=+1, pct_diff=100.00%
  Det #  281, TOF bin #3951: MNe= 2, NeX= 1, diff=+1, pct_diff=100.00%
  Det #  281, TOF bin #959: MNe= 0, NeX= 1, diff=-1, pct_diff=100.00%
  Det #  378, TOF bin #4181: MNe= 1, NeX= 2, diff=-1, pct_diff=50.00%
```

### 2. Generate and save a difference contour plot

```bash
python -m MNeuEventUtils.counts.compare_counts ../benchmark/polref/POLREF00043701.nxs --save-plot polref_diff.png
```

### 3. Display interactive plot with custom contour levels (e.g. 25 levels)

```bash
python -m MNeuEventUtils.counts.compare_counts ../benchmark/ZOOM/ZOOM00058855.nxs --plot --plot-levels 25
```

---

## Python API

You can import and use the comparison and plotting utilities directly in Python:

```python
from MNeuEventUtils.counts import (
    compare_counts,
    plot_difference_contour,
    print_counts_analysis,
    is_last_bin_incomplete,
    CountsComparisonResult,
)

# Compare computed histogram vs reference counts array
result: CountsComparisonResult = compare_counts(
    actual=computed_hist,
    reference=target_counts,
    spectrum_index=spectrum_index,
    period_index=period_index,
    tof_edges=tof_edges_ns,
    exclude_last_bin=True,  # Exclude incomplete last bin when comparing to file counts
    engine_name="MNeuEventLib",
    reference_name="NeXus",
)

# Print detailed summary
print_counts_analysis(result)

# Generate or save contour plot
result.plot_contour(save_path="diff_contour.png", show=False)
```

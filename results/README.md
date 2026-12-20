# Recorded results

This directory holds the numeric outputs behind the MultiFail-Bench paper. The files are the CSV and JSON records produced by the analysis scripts in `scripts/` from the recorded M3FD, KAIST, and LLVIP campaigns. Prediction shards, checkpoints, and dataset pixels are not included; the provenance JSON files list the input hashes and record counts needed to trace each table.

## Top level

- `calibration_summary.csv`: GM-DETR and late-fusion calibration at native filters and confidence 0.25. Columns cover ECE, signed gap, mean confidence, matched fraction, and miss rate.
- `class_miss_summary.csv`: People and Car miss percentages for the matched single and compound conditions, with the change from clean in percentage points.
- `class_miss_runs.csv`: per-run class-miss records used to build the summary.
- `class_miss_provenance.json`: input prediction hashes and run counts for the class-miss analysis.

## Diagnostics

- `compound_miss_interaction.csv`: excess miss rates for GM-DETR across the 14 severity-2 compounds, with pointwise and simultaneous intervals.
- `threshold_summary.csv`: miss rate, precision, FPPI, ECE, and Brier score over confidence thresholds.
- `fppi_budget_runs.csv` and `fppi_curve_runs.csv`: FPPI budget and curve records.
- `reliability_bin_runs.csv`: 15-bin reliability records.
- `stratified_misses.csv`: misses by VRU size and image-space stratum.
- `vru_definition.csv` and `vru_four_models.csv`: validation-derived large-box cutoffs and the four-model comparison at confidence 0.25.
- `kaist_misses.csv` and `kaist_miss_runs.csv`: KAIST Reasonable miss-rate results for the fixed checkpoints.
- `radius4_ap50.csv` and `radius4_ap50_runs.csv`: radius-four split sensitivity for clean, macro, and compound AP50 and the M12/M13 additive contrasts.
- `m3fd_hamming_sensitivity.csv`: cross-partition candidate counts at Hamming radii two through four.
- `*_provenance.json`: hashes and counts for the corresponding analyses.

## Timing

- `gm-timing.json`, `ica-timing.json`, `deformcat-timing.json`, `yolo-timing.json`: batch-one timing records on clean pairs, including parameter counts and per-pair medians.

## Notes

AP50 values are percentages. Miss rates are percentages of annotated targets. Intervals are the exploratory bootstrap ranges reported in the paper. The scripts in `scripts/analyze_its_*.py` and `scripts/analyze_campaign_v2.py` regenerate these records from a recorded campaign tree; see the main README for the expected layout.

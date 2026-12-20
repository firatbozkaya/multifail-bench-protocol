# MultiFail-Bench protocol

MultiFail-Bench evaluates RGB–thermal object detection under 26 single-component and 14 compound degradation profiles. Clean, single-component, and compound evaluations use the same aligned image pairs and annotations. Component draws are shared within a corruption realization. Availability flags indicate that a camera stream was explicitly dropped.

## Install and generate inputs

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m multifailbench conditions
python -m multifailbench corrupt --dataset M3FD --image-id 00012 \
  --rgb /path/to/visible/00012.png --thermal /path/to/infrared/00012.png \
  --profile M12 --severity 2 --realization 0 --out local/00012-M12-s2-r0
```

The command writes two PNGs and a JSON record of the availability flags, seed, and pixel hashes. The measured thermal input uses OpenCV grayscale conversion replicated into three channels. Start with the original 8-bit pairs, preserve the dataset name and exact string image identifiers, and keep annotations in the original RGB coordinate frame. Clean uses severity zero and realization zero. S01 and S02 use severity one. The other profiles have three settings. Run each corrupted setting with realization indices 0, 1, and 2. See [the operator specification](configs/corruption_spec_v1.yaml) for composition order and settings.

The [splits](splits/) contain ordered image IDs, classes, and appearance or capture-group membership for the study cohorts. M3FD has 2,940 training, 420 validation, and 840 test pairs. KAIST and LLVIP supply 2,252 and 3,463 external test pairs. The manifests contain identifiers and grouping metadata. Obtain images and annotations from the providers of [M3FD](https://github.com/JinyuanLiu-CV/TarDAL), [KAIST](https://soonminhwang.github.io/rgbt-ped-detection/), and [LLVIP](https://bupt-ai-cz.github.io/LLVIP/). Keep the original data and model terms when downloading or using third-party assets.

The [M3FD release](https://github.com/JinyuanLiu-CV/TarDAL#details) documents 4,200 registered pairs. The experiments used `M3FD_FULL_v3.tar` (7,252,561,920 bytes), with SHA-256 `fc37bcc1ebce95eece7f4a1c1409fb8447d87a48c7ad5893a5ed14a423e54d78`. This digest identifies the evaluated tar file. Distributions from the dataset provider may use different archive packaging. Check that the supplied data covers all IDs in the split manifest before comparing numbers. The [Hamming-radius audit](splits/m3fd_hamming_sensitivity.csv) reports cross-split candidate pairs at radii two through four on the same partitions.

## Score a detector

Run a detector on each pair, then save one JSON line per image with the same `image_id` used during corruption. Boxes use `[x_min, y_min, x_max, y_max]` in original RGB pixels. Labels are zero-based in the manifest order. Predictions include one score in `[0, 1]` per box. When a detector returns no boxes, use empty arrays.

```json
{"image_id":"example","gt":{"boxes":[[10,12,30,40]],"labels":[0]},"predictions":{"example-detector":{"boxes":[[10,12,30,40]],"labels":[0],"scores":[0.92]}}}
```

```sh
python -m multifailbench score local/predictions.jsonl --model example-detector --classes 1
```

The evaluator computes COCO AP50, AP50:95, class and size AP, miss rate, and 15-bin detection ECE. It uses up to 100 detections per class and image. The paper's strict evaluation retains zero-area proposals as false positives. Compare clean, component and compound shards on the same ordered support. For suite-wide AP, average scores over the fitted runs and corruption realizations, average the severities within each profile, then weight profiles equally. The code in `multifailbench/campaign/uncertainty.py` implements the profile weights, validation selection and paired resampling.

The original late fusion rules are provided by `multifailbench.evaluation.late_fusion.merge`. Give the function two prediction dictionaries with NumPy arrays, weights `[1, 1]` for ordinary WBF or the pair's recorded `valid` flags for flag-aware WBF, the original width and height, and `method="wbf"`. Use `[1, 1]` and `method="nms"` for the late NMS baseline.

For a full split, use `scripts.run_detector` with directories of original images and normalized YOLO annotations. Pair and label filenames use the exact manifest IDs. The adapter receives two OpenCV BGR arrays and the two availability flags. It returns `boxes`, `labels`, and `scores` in the format above, in the original RGB coordinate frame. Load weights once in the adapter module. Set `PYTHONPATH` to include the directory containing the adapter.

```sh
python -m scripts.run_detector --support splits/m3fd.json --split test \
  --rgb /path/to/visible --thermal /path/to/infrared --labels /path/to/labels \
  --adapter my_detector:predict --model my-detector \
  --profile M12 --severity 2 --realization 0 --out local/test-M12-2-r0.jsonl.gz
python -m multifailbench score local/test-M12-2-r0.jsonl.gz --model my-detector --classes 6
```

The adapter command produces a single-model prediction stream. The archived crossed analysis uses the full set of model/seed prediction streams, corresponding run receipts, and resampling plan.

## Reaggregate recorded campaigns

```sh
python -m scripts.freeze_resampling_v2 --support splits/m3fd.json --out local/m3fd-draws
python -m scripts.reproduce_campaign_v2 /path/to/recorded/campaign --out local/reaggregated
python -m scripts.analyze_its_calibration /path/to/recorded/campaign local/calibration.csv
python -m scripts.analyze_its_class_misses /path/to/recorded/campaign local/class-miss
```

The reaggregation command uses an existing campaign tree with `statistics/{main,kaist,llvip}` and the corresponding resampling plans. The calibration and class-miss commands use that tree's `inference/main/full/` prediction shards and corresponding metric records. The package checks file hashes and ordered support before combining results. The source figures and tables can be generated with `scripts/render_campaign_v2.py`, `scripts/render_review_diagnostics.py`, `scripts/render_unified_analysis.py`, and `scripts/render_operator_appendix.py`; use `--help` for inputs and run the renderers as modules with `PYTHONPATH=.:scripts`.

To repeat the detector runs, obtain compatible checkpoints or fit them with the paper's training recipes. The evaluated systems use the [Ultralytics](https://github.com/ultralytics/ultralytics), [GM-DETR](https://github.com/yiming-shaw/GM-DETR), [ICAFusion](https://github.com/chanchanchan97/ICAFusion), and [DeformCAT](https://github.com/jiongger/DeformCAT) implementations. Archived predictions, trained checkpoints, manuscript files, and dataset pixels are outside this source distribution. Independently trained checkpoints can produce different numerical results.

## Recompute the safety diagnostics

Use a recorded campaign with the original prediction and metric receipts. The M3FD analysis uses the validation and test COCO files and shared group, seed, and corruption draws. It returns compound miss interactions, vulnerable-road-user strata, confidence-threshold metrics, FPPI curves, and reliability bins. For KAIST, use the DeformCAT checkout with the Reasonable MR evaluator and improved annotations used for the campaign. The command checks those files and reproduces the clean reference before reporting compound and component results.

```sh
python -m scripts.analyze_its_operating_points /path/to/recorded/campaign local/safety
python -m scripts.analyze_its_kaist_misses /path/to/recorded/campaign /path/to/DeformCAT local/safety
python -m scripts.audit_its_m3fd_split splits/m3fd.json local/safety/m3fd_hamming_sensitivity.csv \
  --archive /path/to/M3FD_FULL_v3.tar
```

Use `--hashes /path/to/original_hashes.json` in place of `--archive` when the experiment's original per-image hash manifest is available. The split audit checks the supplied input against the archived identity before counting unique cross-split pairs.

To reproduce the AP50 sensitivity check, use the saved M3FD campaign predictions and evaluated archive:

```sh
python -m scripts.analyze_its_split_sensitivity /path/to/recorded/campaign local/safety \
  --archive /path/to/M3FD_FULL_v3.tar --workers 8
```

The command drops test images with a direct appearance-hash match to training at Hamming distance four or less in either modality. It reports full and filtered clean, macro, and compound AP50, and both severity-2 additive AP50 contrasts. It uses Numba when installed and checks the results against archived full-set scores and fresh pycocotools calculations on the retained images. The pycocotools fallback can run without Numba.

## Recorded results

The [results](results/) directory contains the numeric outputs behind the paper: calibration and class-miss summaries, compound miss interactions, confidence-threshold and FPPI diagnostics, VRU strata, KAIST miss rates, radius-four split sensitivity, and batch-one timing records. Each file is the CSV or JSON record written by the analysis scripts from the recorded campaigns. The provenance JSON files list the input hashes and counts for traceability. Prediction shards, checkpoints, and dataset pixels are not part of this distribution.

## License

The benchmark source is released under the [MIT License](LICENSE). Third-party data and models have their own terms.

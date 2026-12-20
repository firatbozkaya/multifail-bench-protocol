"""Analyze matched misses, road-user strata, and calibration from saved M3FD predictions."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.inference import physical_conditions, restore_prediction
from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import simultaneous_bootstrap_ranges
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from multifailbench.evaluation.metrics import _evaluate_detections
from multifailbench.evaluation.operating_points import (
    CONFIDENCE_EDGES, detection_operating_point, fppi_prefixes, reliability_bins, retained_matches,
)

LEAD = 'gm::paired'
MODELS = (LEAD, 'ica::paired', 'deformcat::paired', 'yolo26n::late_wbf_valid')
SEEDS = (42, 43, 44)
CLASSES = ('People', 'Car', 'Bus', 'Motorcycle', 'Lamp', 'Truck')
STRATA = CLASSES + ('VRU', 'Large VRU', 'Central-lower VRU')
STRATA_CONDITIONS = {('CLEAN', 0), ('S01', 1), ('M12', 2), ('M13', 2)}
CURVE_CONDITIONS = STRATA_CONDITIONS - {('S01', 1)}
BUDGETS = np.array([.1, .5, 1.])
CURVE_BUDGETS = np.linspace(0, 1.5, 151)
COMMON_THRESHOLD = .25


def read_json(path):
    return json.loads(path.read_text())


def validation_size_cutoffs(coco):
    height = {image['id']: image['height'] for image in coco['images']}
    return {category: float(np.quantile(
        [box['bbox'][3] / height[box['image_id']] for box in coco['annotations']
         if box['category_id'] == category], .75)) for category in (0, 3)}


def target_masks(truth, dimensions, cutoffs):
    """Match mask rows to the 1-based reference COCO annotation IDs."""
    blocks = []
    for sample, (width, height) in zip(truth, dimensions, strict=True):
        boxes, labels = sample['boxes'], sample['labels']
        center_x = (boxes[:, 0] + boxes[:, 2]) / (2 * width)
        bottom = boxes[:, 3] / height
        large = (boxes[:, 3] - boxes[:, 1]) / height
        people, motorcycles = labels == 0, labels == 3
        vru = people | motorcycles
        blocks.append(np.column_stack([
            *(labels == i for i in range(len(CLASSES))), vru,
            (people & (large >= cutoffs[0])) | (motorcycles & (large >= cutoffs[3])),
            vru & (center_x >= 1/3) & (center_x <= 2/3) & (bottom >= .5),
        ]))
    images = np.repeat(np.arange(len(truth)), [len(b['boxes']) for b in truth])
    return np.concatenate(blocks), images


def image_counts(masks, images, count, include):
    result = np.zeros((count, masks.shape[1]), dtype=np.int16)
    np.add.at(result, images[include], masks[include])
    return result


def checked_shard(campaign, manifest, ids, task):
    name = f'test-{task[0]}-{task[1]}-r{task[2]}'
    inference = campaign / 'inference/main/full'
    stats = campaign / 'statistics/main/shards'
    path = inference / (name + '.jsonl.gz')
    receipt = read_json(inference / (name + '.receipt.json'))
    seal = read_json(stats / (name + '.analysis.json'))
    metrics = stats / (name + '.metrics.json')
    expected = dict(status='COMPLETE', fingerprint=manifest['fingerprint'], image_ids=ids,
                    split='test', code=task[0], severity=task[1], replicate=task[2])
    if (name not in manifest['completed'] or any(receipt[k] != v for k, v in expected.items())
            or digest(path) != receipt['sha256'] or seal['status'] != 'COMPLETE'
            or seal['scientific_identity']['predictions_sha256'] != receipt['sha256']
            or digest(metrics) != seal['outputs'][metrics.name]):
        raise ValueError(f'Prediction or metric identity changed: {name}')
    archived = {(r['model'], r['training_seed']): r['metrics'] for r in read_json(metrics)}
    return path, archived, receipt['sha256']


def threshold_rows(info, scores, matched, image_count, target_count):
    for threshold in (None, *np.linspace(0, 1, 21)):
        keep = slice(None) if threshold is None else scores >= threshold
        yield dict(**info, threshold='native' if threshold is None else round(threshold, 2),
                   **detection_operating_point(scores[keep], matched[keep], image_count, target_count))


def budget_rows(info, scores, matched, image_count, target_count):
    scores, matched, ends, supported = fppi_prefixes(scores, matched, image_count, CURVE_BUDGETS)
    prefix_tp = np.r_[0, np.cumsum(matched)]
    for budget, end, valid in zip(CURVE_BUDGETS, ends, supported, strict=True):
        budget = round(float(budget), 2)
        fp = int(end - prefix_tp[end])
        yield dict(**info, fppi_budget=budget, supported=bool(valid), candidates=int(end),
                   fppi=fp/image_count, miss_percent=100 * (1-prefix_tp[end]/target_count),
                   threshold=float(scores[end-1]) if end else None)


def check_fresh_threshold(predictions, truth, scores, matched):
    limited = []
    for pred in predictions:
        keep = pred['scores'] >= COMMON_THRESHOLD
        limited.append({name: values[keep] for name, values in pred.items()})
    fresh = _evaluate_detections(limited, truth, len(CLASSES), ap50_only=True,
                                 include_zero_area_predictions=True, accumulate=False)
    fresh_scores, annotation_ids = retained_matches(fresh)
    keep = scores >= COMMON_THRESHOLD
    if not (np.array_equal(fresh_scores, scores[keep])
            and np.array_equal(annotation_ids > 0, matched[keep])):
        raise ValueError('Fixed-threshold prefix does not reproduce fresh COCO matches')


def analyze_shard(campaign, manifest, ids, dimensions, cutoffs, task):
    code, severity, replicate = task
    is_strata = (code, severity) in STRATA_CONDITIONS
    is_curve = (code, severity) in CURVE_CONDITIONS
    models = MODELS if is_strata else (LEAD,)
    model_runs = [(model, seed, f'{model}::s{seed}') for model in models for seed in SEEDS]
    path, archived, prediction_digest = checked_shard(campaign, manifest, ids, task)
    truth, actual_ids, predictions = [], [], {key: [] for _, _, key in model_runs}
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            image = json.loads(line)
            actual_ids.append(image['image_id'])
            truth.append(dict(boxes=np.asarray(image['gt']['boxes'], np.float32).reshape(-1, 4),
                              labels=np.asarray(image['gt']['labels'], dtype=int)))
            for key, values in predictions.items():
                values.append(restore_prediction(image['predictions'][key]))
    if actual_ids != ids:
        raise ValueError(f'Changed held-out support: {path.name}')
    masks, images = target_masks(truth, dimensions, cutoffs)
    target_count = len(images)
    target_counts = image_counts(masks, images, len(ids), slice(None))
    thresholds, budgets, reliability, strata = [], [], [], {}
    for model, seed, key in model_runs:
        evaluator = _evaluate_detections(predictions[key], truth, len(CLASSES), ap50_only=True,
                                         include_zero_area_predictions=True, accumulate=False)
        scores, annotation_ids = retained_matches(evaluator)
        matched = annotation_ids > 0
        if len(set(annotation_ids[matched])) != matched.sum():
            raise ValueError(f'Non-unique target matching: {path.name}, {key}')
        summary = detection_operating_point(scores, matched, len(ids), target_count)
        reference = archived[model, seed]
        for new_key, old_key in [('ece_percent', 'ECE'), ('miss_percent', 'overall_fnr')]:
            result, expected = summary[new_key], reference[old_key]
            if ((result is None) != (expected is None)
                    or result is not None and abs(result - expected) > 1e-10):
                raise ValueError(f'Archived {old_key} parity failed: {path.name}, {key}')
        above = scores >= COMMON_THRESHOLD
        native_hits = image_counts(masks, images, len(ids), annotation_ids[matched] - 1)
        fixed_hits = image_counts(masks, images, len(ids), annotation_ids[above & matched] - 1)
        strata[model, seed] = np.stack([target_counts - native_hits, target_counts - fixed_hits])
        if is_curve:
            info = dict(condition=code, severity=severity, replicate=replicate, seed=seed, model=model)
            thresholds.extend(threshold_rows(info, scores, matched, len(ids), target_count))
            budgets.extend(budget_rows(info, scores, matched, len(ids), target_count))
            for threshold in (None, COMMON_THRESHOLD):
                keep = slice(None) if threshold is None else above
                count, confidence, correct = reliability_bins(scores[keep], matched[keep])
                for i, (n, mass, positives) in enumerate(zip(count, confidence, correct, strict=True)):
                    reliability.append(dict(
                        **info, threshold='native' if threshold is None else threshold,
                        low=CONFIDENCE_EDGES[i], high=CONFIDENCE_EDGES[i+1],
                        count=int(n), sum_confidence=float(mass), matched=int(positives),
                    ))
            if seed == SEEDS[0] and replicate == 0:
                check_fresh_threshold(predictions[key], truth, scores, matched)
    # Byte-stable geometry check across conditions, rather than only target counts.
    truth_hash = hashlib.sha256()
    for image in truth:
        truth_hash.update(np.asarray(len(image['labels']), dtype='<i8').tobytes())
        truth_hash.update(image['labels'].astype('<i8').tobytes())
        truth_hash.update(image['boxes'].astype('<f4').tobytes())
    print(f'{path.name}: {len(model_runs)} archived ECE and miss-rate checks', flush=True)
    return dict(checksum=prediction_digest, truth=truth_hash.hexdigest(), targets=target_counts,
                strata=strata, thresholds=thresholds, fppi=budgets, reliability=reliability)


def crossed_weights(campaign, support_path, image_count):
    plan = campaign / 'statistics/plan'
    manifest = read_json(plan / 'manifest.json')
    draw_path = plan / 'draws.npz'
    if (manifest['support_sha256'] != digest(support_path)
            or manifest['draws_sha256'] != digest(draw_path) or manifest['n_boot'] != 1000):
        raise ValueError('Frozen resampling inputs changed')
    with np.load(draw_path, allow_pickle=False) as draw:
        offsets = draw['test_offsets']
        indices = draw['test_indices']
        images = np.stack([np.bincount(indices[a:b], minlength=image_count)
                           for a, b in zip(offsets[:-1], offsets[1:])]).astype(float)
        axis_weights = [np.stack([(draw[key] == i).mean(axis=1) for i in range(3)], axis=1)
                        for key in ('training', 'corruption')]
    return images, *axis_weights, manifest['draws_sha256']


def bootstrap_rates(tasks, results, targets, weights):
    images, training, corruptions, _ = weights
    denom = images @ targets
    total = targets.sum(axis=0)
    if np.any(denom[:, :len(CLASSES)] == 0):
        raise ValueError('A frozen draw drops a canonical class')
    samples = {}
    point = {}
    for task in tasks:
        code, severity, replicate = task
        for (model, seed), hits in results[task]['strata'].items():
            key = code, severity, model
            if key not in samples:
                samples[key] = np.zeros((len(images), 2, len(STRATA)))
                point[key] = np.zeros((2, len(STRATA)))
            rate = np.divide(100 * hits.sum(axis=1), total, where=total > 0,
                             out=np.full((2, len(STRATA)), np.nan))
            resampled = np.stack([images @ counts for counts in hits], axis=1)
            draws = np.divide(100 * resampled, denom[:, None], where=denom[:, None] > 0,
                              out=np.full_like(resampled, np.nan, dtype=float))
            axis = training[:, SEEDS.index(seed)]
            if code != 'CLEAN':
                axis = axis * corruptions[:, replicate]
            samples[key] += draws * axis[:, None, None]
            point[key] += rate / (3 if code == 'CLEAN' else 9)
    return point, samples


def interactions(components, point, samples):
    rows = []
    family_points = []
    family_draws = []
    family_rows = []
    for compound, controls in components.items():
        keys = [(*key, LEAD) for key in (*controls, compound, ('CLEAN', 0))]
        a, b, joint, clean = [point[key] for key in keys]
        draw_a, draw_b, draw_joint, draw_clean = [samples[key] for key in keys]
        excess = joint - a - b + clean
        boot = draw_joint - draw_a - draw_b + draw_clean
        low, high = np.quantile(boot[:, :, :len(CLASSES)], [.025, .975], axis=0)
        for t, threshold in enumerate(('native', '0.25')):
            for c, category in enumerate(CLASSES):
                row = dict(condition=compound[0], severity=compound[1], model=LEAD,
                           component_a=controls[0][0], severity_a=controls[0][1],
                           component_b=controls[1][0], severity_b=controls[1][1],
                           threshold=threshold, category=category, excess_miss_pp=excess[t, c],
                           pointwise_low=low[t, c], pointwise_high=high[t, c],
                           simultaneous_low=None, simultaneous_high=None)
                rows.append(row)
                if compound[1] == 2 and t == 1 and c in (0, 1):
                    family_rows.append(row)
                    family_points.append(excess[t, c])
                    family_draws.append(boot[:, t, c])
    ranges = simultaneous_bootstrap_ranges(family_points, np.column_stack(family_draws))
    for row, low, high in zip(family_rows, ranges['low'], ranges['high'], strict=True):
        row.update(simultaneous_low=low, simultaneous_high=high)
    return rows, float(ranges['critical'])


def strata_summary(point, samples, totals):
    for code, severity in sorted(STRATA_CONDITIONS):
        for model in MODELS:
            key = code, severity, model
            for t, threshold in enumerate(('native', '0.25')):
                for c, category in enumerate(STRATA):
                    sample = samples[key][:, t, c]
                    finite = sample[np.isfinite(sample)]
                    low, high = np.quantile(finite, [.025, .975]) if finite.size else (None, None)
                    yield dict(condition=code, severity=severity, model=model, threshold=threshold,
                               category=category, targets=int(totals[c]),
                               miss_percent=point[key][t, c] if totals[c] else None,
                               pointwise_low=low, pointwise_high=high,
                               finite_draws=len(finite))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def mean_rows(rows, group_keys, numeric_keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    for key, group in groups.items():
        stats = {}
        for field in numeric_keys:
            values = [r[field] for r in group if r[field] is not None]
            stats[field] = float(np.mean(values)) if values else None
        yield dict(zip(group_keys, key), runs=len(group), **stats)


def check_paper_parity(point, thresholds, reference_dir):
    with (reference_dir / 'class_miss_summary.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['model'] != LEAD:
                continue
            key = row['condition'], int(row['severity']), LEAD
            miss = point[key][0, CLASSES.index(row['category'])]
            if abs(miss - float(row['miss_percent'])) > 1e-9:
                raise ValueError(f'Native class-miss baseline shifted: {key}')
    with (reference_dir / 'calibration_summary.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = row['condition'], int(row['severity'])
            if row['model'] != LEAD or key not in CURVE_CONDITIONS:
                continue
            for threshold, new, old in [('native', 'ece_percent', 'ece'), (.25, 'miss_percent', 'miss_at_025')]:
                measured = next(r[new] for r in thresholds if r['condition'] == key[0]
                                and r['model'] == LEAD and r['threshold'] == threshold)
                if abs(measured - float(row[old])) > 1e-9:
                    raise ValueError(f'Calibration baseline shifted: {key}, {threshold}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--reference-dir', type=Path, help='Directory with original summary CSVs')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    support_path = args.campaign / 'support/m3fd_grouped.json'
    ids = read_json(support_path)['splits']['test']
    inputs = args.campaign / 'training-inputs'
    val_coco = inputs / 'coco_val.json'
    test_coco = inputs / 'coco_test.json'
    cutoffs = validation_size_cutoffs(read_json(val_coco))
    sizes = {image['id']: (image['width'], image['height']) for image in read_json(test_coco)['images']}
    dimensions = [sizes[int(i)] for i in ids]
    engine = MultiFailCorruptionEngine()
    components = {}
    for code, severity in engine.list_all_conditions():
        if code.startswith('M'):
            components[code, severity] = tuple(
                (component, 1 if engine.profiles[component].get('binary_only') else severity)
                for component in engine.profiles[code]['components'])
    conditions = {('CLEAN', 0), *components, *(key for pair in components.values() for key in pair)}
    tasks = physical_conditions(sorted(conditions), [0, 1, 2])
    inference = args.campaign / 'inference/main/full'
    manifest = read_json(inference / 'manifest.json')
    if manifest['status'] != 'COMPLETE' or manifest['identity']['config']['dataset'] != 'M3FD':
        raise ValueError('Complete M3FD campaign required')
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {task: pool.submit(analyze_shard, args.campaign, manifest, ids,
                                     dimensions, cutoffs, task) for task in tasks}
        for task, future in futures.items():
            results[task] = future.result()
    clean_result = results['CLEAN', 0, 0]
    targets = clean_result['targets']
    if any(r['truth'] != clean_result['truth'] or not np.array_equal(r['targets'], targets)
           for r in results.values()):
        raise ValueError('Reference ground truth changed across conditions')
    weights = crossed_weights(args.campaign, support_path, len(ids))
    point, samples = bootstrap_rates(tasks, results, targets, weights)
    interaction_rows, critical = interactions(components, point, samples)
    threshold_runs = [row for result in results.values() for row in result['thresholds']]
    threshold_summary = list(mean_rows(threshold_runs, ('condition', 'severity', 'model', 'threshold'),
                                      tuple(threshold_runs[0].keys())[6:]))
    if args.reference_dir:
        check_paper_parity(point, threshold_summary, args.reference_dir)
    fppi_runs = [row for result in results.values() for row in result['fppi']]
    reliability = [row for result in results.values() for row in result['reliability']]
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, rows in [
        ('compound_miss_interaction.csv', interaction_rows),
        ('stratified_misses.csv', list(strata_summary(point, samples, targets.sum(axis=0)))),
        ('threshold_summary.csv', threshold_summary),
        ('fppi_curve_runs.csv', fppi_runs),
        ('fppi_budget_runs.csv', [r for r in fppi_runs if r['fppi_budget'] in BUDGETS]),
        ('reliability_bin_runs.csv', reliability),
    ]:
        write_csv(args.out / filename, rows)
    receipt = dict(
        predictions_sha256={f'{c}-{s}-r{r}': results[c, s, r]['checksum'] for c, s, r in tasks},
        ground_truth_sha256=clean_result['truth'], support_sha256=digest(support_path),
        validation_annotations_sha256=digest(val_coco), test_annotations_sha256=digest(test_coco),
        resampling_sha256=weights[-1], training_seeds=list(SEEDS),
        simultaneous_family='GM-DETR at confidence >= .25, severity 2: 14 compounds x People and Car',
        simultaneous_critical=critical, validation_large_vru_height_fraction=cutoffs,
        native_ece_miss_parity_checks=sum(2*len(r['strata']) for r in results.values()),
    )
    (args.out / 'm3fd_diagnosis_provenance.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()

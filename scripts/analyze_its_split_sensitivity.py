"""Recompute AP50 on M3FD after excluding direct radius-four train neighbors."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from itertools import repeat
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.inference import physical_conditions, restore_prediction
from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import canonical_models, profile_weights
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from multifailbench.evaluation.metrics import compute_ap_per_class, prepare_ap50_resampling
from scripts.analyze_its_operating_points import CLASSES, SEEDS, checked_shard, read_json
from scripts.audit_its_m3fd_split import cross_split_hits, load_hash_records

try:
    from numba import njit
except ImportError:
    njit = None

try:
    from orjson import loads
except ImportError:
    from json import loads


def image_matches(boxes, labels, scores, truth, truth_labels, n_classes):
    """Match strict COCO AP50 boxes within an image, with no crowd/ignore targets."""
    selected = np.zeros(len(scores), dtype=np.bool_)
    matched = np.zeros(len(scores), dtype=np.bool_)
    used = np.zeros(len(truth), dtype=np.bool_)
    counts = np.zeros(n_classes, dtype=np.int64)
    for i in np.argsort(-scores, kind='mergesort'):
        category = labels[i]
        if counts[category] == 100:
            continue
        selected[i] = True
        counts[category] += 1
        x1, y1, x2, y2 = boxes[i]
        area = (x2-x1)*(y2-y1)
        best = -1
        minimum = .50
        for g in range(len(truth)):
            if used[g] or category != truth_labels[g]:
                continue
            gx1, gy1, gx2, gy2 = truth[g]
            width = min(gx2, x2) - max(gx1, x1)
            height = min(gy2, y2) - max(gy1, y1)
            if width <= 0 or height <= 0:
                continue
            intersection = width*height
            iou = intersection / (area + (gx2-gx1)*(gy2-gy1) - intersection)
            # COCO selects the later available ground truth on an IoU tie.
            if iou >= minimum:
                minimum, best = iou, g
        if best >= 0:
            used[best] = True
            matched[i] = True
    return selected, matched


if njit is not None:
    image_matches = njit(cache=True)(image_matches)


def pooled_ap50(scores, classes, matched, image_index, target_counts, keep):
    """COCO 101-point precision on a stable sort of the retained image records."""
    ap = []
    eligible = keep[image_index]
    for category, targets in enumerate(target_counts[keep].sum(axis=0)):
        if targets == 0:
            continue
        picks = (classes == category) & eligible
        order = np.argsort(-scores[picks], kind='stable')
        tp = np.cumsum(matched[picks][order], dtype=float)
        if not len(tp):
            ap.append(0.)
            continue
        precision = tp / (np.arange(1, len(tp)+1) + np.spacing(1))
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        index = np.searchsorted(tp / targets, np.linspace(0, 1, 101))
        sampled = np.zeros(101)
        valid = index < len(tp)
        sampled[valid] = envelope[index[valid]]
        ap.append(float(sampled.mean()))
    return 100 * np.mean(ap)


def prepare_matches(predictions, truth):
    pieces = []
    lengths = []
    for pred, sample in zip(predictions, truth, strict=True):
        boxes = pred['boxes']
        labels = pred['labels'].astype(np.int64)
        scores = pred['scores']
        if (np.any(labels < 0) or np.any(labels >= len(CLASSES))
                or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
                or np.any(boxes[:, 2:] < boxes[:, :2])):
            raise ValueError('Invalid stored prediction')
        selected, matched = image_matches(boxes.astype(float), labels, scores,
                                          sample['boxes'], sample['labels'], len(CLASSES))
        pieces.append((scores[selected], labels[selected], matched[selected]))
        lengths.append(int(selected.sum()))
    scores, labels, matched = (np.concatenate(column) for column in zip(*pieces))
    return scores, labels, matched, np.repeat(np.arange(len(truth)), lengths)


def analyze_shard(campaign, manifest, ids, keep, task):
    path, archived, checksum = checked_shard(campaign, manifest, ids, task)
    with gzip.open(path, 'rb') as stream:
        images = [loads(line) for line in stream]
    if [image['image_id'] for image in images] != ids:
        raise ValueError(f'Unexpected shard order: {path.name}')
    truth = [dict(boxes=np.asarray(image['gt']['boxes'], dtype=np.float32).reshape(-1, 4)
                  .astype(float), labels=np.asarray(image['gt']['labels'], dtype=np.int64))
             for image in images]
    all_images = np.ones(len(ids), dtype=bool)
    targets = np.stack([np.bincount(image['labels'], minlength=len(CLASSES)) for image in truth])
    if not np.all(targets[keep].sum(axis=0) > 0):
        raise ValueError(f'Subset loses a class: {path.name}')
    result = []
    for model in canonical_models():
        for seed in SEEDS:
            key = f'{model}::s{seed}'
            predictions = [restore_prediction(image['predictions'][key]) for image in images]
            if njit is None:
                evaluate = prepare_ap50_resampling(predictions, truth, len(CLASSES),
                                                  include_zero_area_predictions=True)
                full, subset = [evaluate(np.flatnonzero(mask)) for mask in (all_images, keep)]
            else:
                matches = prepare_matches(predictions, truth)
                full, subset = [pooled_ap50(*matches, targets, mask) for mask in (all_images, keep)]
            if not np.isclose(full, archived[model, seed]['mAP_50'], rtol=0, atol=1e-10):
                raise ValueError(f'Full-support AP50 parity failed for {path.name}, {key}: {full}')
            # Independently re-evaluate the retained clean split and compound examples.
            if seed == SEEDS[0] and task in [('CLEAN', 0, 0), ('M12', 2, 0), ('M13', 2, 0)]:
                reference = compute_ap_per_class(
                    [p for p, use in zip(predictions, keep, strict=True) if use],
                    [g for g, use in zip(truth, keep, strict=True) if use],
                    len(CLASSES), ap50_only=True, include_zero_area_predictions=True,
                )['mAP_50']
                if not np.isclose(subset, reference, rtol=0, atol=1e-10):
                    raise ValueError(f'Retained-support COCO parity failed for {path.name}, {key}')
            result.append(dict(condition=task[0], severity=task[1], replicate=task[2], model=model,
                               seed=seed, full_ap50=float(full), retained_ap50=float(subset)))
    print(f'{path.name}: {len(result)} archived AP50 checks', flush=True)
    return result, checksum


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, conditions, engine):
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row['model'], row['condition'], row['severity']].append(
            (row['full_ap50'], row['retained_ap50']))
    summaries = []
    for model in canonical_models():
        values = {condition: np.mean(by_condition[(model, *condition)], axis=0)
                  for condition in conditions}

        def interaction(code):
            a, b = engine.profiles[code]['components']
            sa, sb = [1 if engine.profiles[c].get('binary_only') else 2 for c in (a, b)]
            return values[code, 2] - values[a, sa] - values[b, sb] + values['CLEAN', 0]

        paired = np.array([values[k] for k in conditions])
        for name, result in [
            ('clean_ap50', values['CLEAN', 0]),
            ('macro_ap50', profile_weights(conditions, 'all') @ paired),
            ('compound_ap50', profile_weights(conditions, 'compound') @ paired),
            ('M12_s2_additive', interaction('M12')),
            ('M13_s2_additive', interaction('M13')),
        ]:
            summaries.append(dict(model=model, metric=name, full=float(result[0]),
                                  retained=float(result[1]), delta=float(result[1]-result[0])))
    return summaries


def direct_train_test_pairs(records, split):
    membership, hits = cross_split_hits(records, split)
    pairs = sorted({pair for distance in hits.values() for pair in distance
                    if {membership[i] for i in pair} == {'train', 'test'}})
    excluded = {i for pair in pairs for i in pair if membership[i] == 'test'}
    return pairs, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('out', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--hashes', type=Path, help='Original per-image hash manifest')
    source.add_argument('--archive', type=Path, help='Evaluated M3FD tar file')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    support = args.campaign/'support/m3fd_grouped.json'
    split = read_json(support)
    ids = split['splits']['test']
    records = load_hash_records(split, hashes=args.hashes, archive=args.archive)
    pairs, excluded = direct_train_test_pairs(records, split)
    keep = np.array([i not in excluded for i in ids])
    if not excluded or not np.any(keep):
        raise ValueError('Unexpected radius-four exclusion support')
    print(f'{len(pairs)} train/test pairs; {len(excluded)} unique test images removed; '
          f'{int(keep.sum())} retained', flush=True)
    engine = MultiFailCorruptionEngine()
    conditions = engine.list_all_conditions()
    tasks = physical_conditions(conditions, [0, 1, 2])
    manifest = read_json(args.campaign/'inference/main/full/manifest.json')
    if manifest['status'] != 'COMPLETE' or manifest['identity']['config']['dataset'] != 'M3FD':
        raise ValueError('Complete M3FD prediction campaign required')
    if njit is not None:
        empty = np.empty((0, 4))
        image_matches(empty, np.empty(0, np.int64), np.empty(0, np.float32), empty,
                      np.empty(0, np.int64), len(CLASSES))
    results, hashes = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        completed = pool.map(analyze_shard, repeat(args.campaign), repeat(manifest), repeat(ids),
                             repeat(keep), tasks, chunksize=1)
        for task, (rows, checksum) in zip(tasks, completed, strict=True):
            results.extend(rows)
            hashes[f'{task[0]}-{task[1]}-r{task[2]}'] = checksum
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/'radius4_ap50.csv', summarize(results, conditions, engine))
    write_csv(args.out/'radius4_ap50_runs.csv', results)
    (args.out/'radius4_ap50_provenance.json').write_text(json.dumps(dict(
        hamming_radius=4, direct_train_test_pairs=len(pairs), excluded_test_ids=sorted(excluded),
        retained_test_images=int(keep.sum()), full_test_images=len(ids),
        ordered_support_sha256=digest(support), appearance_hashes_sha256=split['hashes_sha256'],
        predictions_sha256=hashes, archived_full_score_checks=len(results),
        independently_rescored_subset_points=3*len(canonical_models()),
        policy='Drop test endpoints of direct train/test edges in either modality; keep original fits',
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()

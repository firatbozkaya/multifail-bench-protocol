"""Recompute the ITS paper's exploratory miss rates from sealed M3FD predictions."""

import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from multifailbench.campaign.inference import restore_prediction
from multifailbench.campaign.tasks import digest
from multifailbench.evaluation.metrics import _evaluate_detections

CONDITIONS = [('CLEAN', 0), ('S01', 1), ('T04', 2), ('M12', 2),
              ('S02', 1), ('R07', 2), ('M13', 2)]
MODELS = ['gm::paired', 'yolo11n::rgb', 'yolo11n::late_nms']
SEEDS = [42, 43, 44]
CATEGORIES = {0: 'People', 1: 'Car'}


def read_json(path):
    return json.loads(path.read_text())


def analyze_shard(campaign, manifest, image_ids, code, severity, replicate):
    name = f'test-{code}-{severity}-r{replicate}'
    if name not in manifest['completed']:
        raise ValueError(f'Shard is missing from the completed inference inventory: {name}')
    inference = campaign / 'inference/main/full'
    statistics = campaign / 'statistics/main/shards'
    prediction_path = inference / f'{name}.jsonl.gz'
    receipt_path = inference / f'{name}.receipt.json'
    receipt = read_json(receipt_path)
    expected = dict(status='COMPLETE', fingerprint=manifest['fingerprint'], image_ids=image_ids,
                    split='test', code=code, severity=severity, replicate=replicate)
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError(f'Unexpected prediction receipt: {name}')
    if digest(prediction_path) != receipt['sha256']:
        raise ValueError(f'Changed prediction shard: {name}')
    seal = read_json(statistics / f'{name}.analysis.json')
    metric_name = f'{name}.metrics.json'
    metric_path = statistics / metric_name
    if (seal['status'] != 'COMPLETE' or digest(metric_path) != seal['outputs'][metric_name]
            or seal['scientific_identity']['predictions_sha256'] != receipt['sha256']):
        raise ValueError(f'Invalid historical metric seal: {name}')
    metrics = {(row['model'], row['training_seed']): row['metrics']['overall_fnr']
               for row in read_json(metric_path)}

    with gzip.open(prediction_path, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    if [row['image_id'] for row in rows] != image_ids:
        raise ValueError(f'Changed test support: {name}')
    raw_truth = [row['gt'] for row in rows]
    truth_digest = hashlib.sha256(json.dumps(raw_truth, sort_keys=True).encode()).hexdigest()
    ground_truth = [dict(boxes=np.asarray(record['boxes'], dtype=np.float32).reshape(-1, 4),
                         labels=np.asarray(record['labels'])) for record in raw_truth]
    totals = np.bincount(np.concatenate([row['labels'].astype(int) for row in ground_truth]),
                         minlength=6)
    results = []
    for model in MODELS:
        for seed in SEEDS:
            predictions = [restore_prediction(row['predictions'][f'{model}::s{seed}']) for row in rows]
            evaluator = _evaluate_detections(predictions, ground_truth, 6, ap50_only=True,
                                             include_zero_area_predictions=True)
            matched = np.zeros(6, dtype=int)
            for record in evaluator.evalImgs:
                if record is not None:
                    matched[record['category_id']] += np.count_nonzero(
                        (record['dtMatches'][0] > 0) & ~record['dtIgnore'][0])
            overall_fnr = 100 * (1 - matched.sum() / totals.sum())
            if not np.isclose(overall_fnr, metrics[model, seed], rtol=0, atol=1e-10):
                raise ValueError(f'All-class miss rate differs from the sealed result: {name}, {model}, {seed}')
            for category, label in CATEGORIES.items():
                total = int(totals[category])
                missed = total - int(matched[category])
                if total <= 0 or not 0 <= missed <= total:
                    raise ValueError(f'Invalid counts for {label}: {name}')
                results.append(dict(condition=code, severity=severity, replicate=replicate,
                                    model=model, seed=seed, category=label, targets=total, missed=missed,
                                    miss_percent=100 * missed / total))
    return dict(name=name, predictions_sha256=receipt['sha256'], truth_sha256=truth_digest,
                overall_fnr_parity_checks=len(MODELS) * len(SEEDS)), results


def summarize(rows):
    summary = []
    clean = {}
    for code, severity in CONDITIONS:
        for model in MODELS:
            for category in CATEGORIES.values():
                group = [row for row in rows if (row['condition'], row['model'], row['category']) ==
                         (code, model, category)]
                expected = 3 if code == 'CLEAN' else 9
                if len(group) != expected or len({row['targets'] for row in group}) != 1:
                    raise ValueError(f'Incomplete aggregation for {code}, {model}, {category}')
                miss_percent = float(np.mean([row['miss_percent'] for row in group]))
                if code == 'CLEAN':
                    clean[model, category] = miss_percent
                summary.append(dict(condition=code, severity=severity, model=model, category=category,
                                    targets_per_run=group[0]['targets'], runs=expected,
                                    miss_percent=miss_percent,
                                    delta_from_clean_pp=miss_percent - clean[model, category]))
    return summary


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    manifest_path = args.campaign / 'inference/main/full/manifest.json'
    manifest = read_json(manifest_path)
    config = manifest['identity']['config']
    if manifest['status'] != 'COMPLETE' or config['dataset'] != 'M3FD':
        raise ValueError('The analysis requires a complete controlled M3FD campaign')
    support_path = args.campaign / 'support/m3fd_grouped.json'
    support_sha256 = digest(support_path)
    if support_sha256 != config['support_sha256']:
        raise ValueError('The evaluation split does not match the inference manifest')
    support = read_json(support_path)
    if any(support['names'][index] != label for index, label in CATEGORIES.items()):
        raise ValueError('The requested categories do not match the canonical label map')
    image_ids = support['splits']['test']
    if len(set(image_ids)) != 840 or len(image_ids) != 840:
        raise ValueError('The analysis requires the complete 840-image test support')

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(analyze_shard, args.campaign, manifest, image_ids, code, severity, replicate)
                for code, severity in CONDITIONS for replicate in range(1 if code == 'CLEAN' else 3)]
        shards, shard_rows = zip(*(job.result() for job in jobs))
    if len({shard['truth_sha256'] for shard in shards}) != 1:
        raise ValueError('Ground-truth annotations changed across conditions')
    rows = [row for group in shard_rows for row in group]
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'class_miss_runs.csv', rows)
    write_csv(args.output / 'class_miss_summary.csv', summary)
    proof = dict(inference_manifest_sha256=digest(manifest_path), support_sha256=support_sha256,
                 shards=shards, image_count=len(image_ids),
                 all_class_fnr_parity_checks=sum(row['overall_fnr_parity_checks'] for row in shards),
                 source_sha256=digest(Path(__file__)),
                 evaluator_sha256=digest(Path(__file__).resolve().parents[1] / 'multifailbench/evaluation/metrics.py'))
    (args.output / 'class_miss_provenance.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(f"Verified {proof['all_class_fnr_parity_checks']} all-class miss rates against sealed results.")


if __name__ == '__main__':
    main()

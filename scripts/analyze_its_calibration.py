"""Summarize confidence and fixed-threshold misses on matched M3FD predictions."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.inference import restore_prediction
from multifailbench.campaign.tasks import digest
from multifailbench.evaluation.metrics import _evaluate_detections

CONDITIONS = {'CLEAN': 0, 'S01': 1, 'T04': 2, 'M12': 2, 'S02': 1, 'R07': 2, 'M13': 2}
MODELS = ['gm::paired', 'yolo11n::late_wbf', 'yolo11n::late_wbf_valid',
          'yolo26n::late_wbf', 'yolo26n::late_wbf_valid']


def detection_summary(predictions, truth):
    evaluator = _evaluate_detections(predictions, truth, 6, .50, True,
                                     include_zero_area_predictions=True)
    scores, matches = [], []
    for image in evaluator.evalImgs:
        if image is None or image['aRng'] != evaluator.params.areaRng[0]:
            continue
        keep = ~image['dtIgnore'][0]
        scores.extend(np.asarray(image['dtScores'])[keep])
        matches.extend(image['dtMatches'][0, keep] > 0)
    scores, matches = np.asarray(scores), np.asarray(matches, dtype=bool)
    if not len(scores):
        return dict(ece=None, signed_gap=None, mean_confidence=None, match_fraction=None,
                    miss_at_025=100.0)
    bins = np.minimum((scores * 15).astype(int), 14)
    ece = np.abs(np.bincount(bins, weights=scores-matches, minlength=15)).sum()/len(scores)
    matched_above = np.count_nonzero(matches & (scores >= .25))
    return dict(ece=100*ece, signed_gap=100*(scores.mean()-matches.mean()),
                mean_confidence=100*scores.mean(), match_fraction=100*matches.mean(),
                miss_at_025=100*(1 - matched_above/sum(len(row['boxes']) for row in truth)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.campaign/'inference/main/full'
    manifest = json.loads((root/'manifest.json').read_text())
    result = []
    for code, severity in CONDITIONS.items():
        measurements = {model: [] for model in MODELS}
        hashes = []
        for replicate in (range(1) if code == 'CLEAN' else range(3)):
            name = f'test-{code}-{severity}-r{replicate}'
            predictions = root/(name+'.jsonl.gz')
            receipt = json.loads((root/(name+'.receipt.json')).read_text())
            stats = args.campaign/'statistics/main/shards'
            seal = json.loads((stats/(name+'.analysis.json')).read_text())
            metrics = stats/(name+'.metrics.json')
            if (manifest['status'] != 'COMPLETE' or receipt['status'] != 'COMPLETE'
                    or seal['status'] != 'COMPLETE' or receipt['fingerprint'] != manifest['fingerprint']
                    or digest(predictions) != receipt['sha256']
                    or seal['scientific_identity']['predictions_sha256'] != receipt['sha256']
                    or seal['outputs'][metrics.name] != digest(metrics)):
                raise ValueError(f'Prediction or metric identity changed: {name}')
            hashes.append(receipt['sha256'])
            archived = {(r['model'], r['training_seed']): r['metrics']['ECE']
                        for r in json.loads(metrics.read_text())}
            truth, ids = [], []
            names = {f'{model}::s{seed}': (model, seed) for model in MODELS for seed in [42, 43, 44]}
            records = {key: [] for key in names}
            with gzip.open(predictions, 'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    ids.append(row['image_id'])
                    truth.append(dict(boxes=np.asarray(row['gt']['boxes'], np.float32).reshape(-1, 4),
                                      labels=np.asarray(row['gt']['labels'])))
                    for key in records:
                        records[key].append(restore_prediction(row['predictions'][key]))
            if ids != receipt['image_ids'] or len(ids) != 840:
                raise ValueError(f'Unexpected ordered support: {name}')
            for key, (model, seed) in names.items():
                summary = detection_summary(records[key], truth)
                reference = archived[model, seed]
                if ((summary['ece'] is None) != (reference is None)
                        or reference is not None and abs(summary['ece'] - reference) > 1e-10):
                    raise ValueError(f'Calibration parity failed: {name}, {key}')
                measurements[model].append(summary)
        for model, runs in measurements.items():
            averages = {key: np.mean([r[key] for r in runs]) if all(r[key] is not None for r in runs) else ''
                        for key in runs[0]}
            result.append(dict(condition=code, severity=severity, model=model, runs=len(runs),
                               **averages, predictions_sha256=';'.join(hashes)))
        print(f'{code}: verified {len(hashes)*len(MODELS)*3} archived ECE values', flush=True)
    with args.output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)


if __name__ == '__main__':
    main()

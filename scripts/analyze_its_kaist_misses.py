"""Recompute clean and compound KAIST Reasonable MR from saved detections."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from multifailbench.campaign.inference import physical_conditions
from multifailbench.campaign.kaist_mr import corrected_reasonable_mr
from multifailbench.campaign.tasks import digest

CONDITIONS = [('CLEAN', 0), ('S01', 1), ('T04', 2), ('M12', 2),
              ('S02', 1), ('R07', 2), ('M13', 2)]
SUBSETS = {'all': (range(2252), 1455), 'day': (range(1455), 989),
           'night': (range(1455, 2252), 466)}


def analyze_shard(condition, root, inventory, truth, native_root):
    code, severity, replicate = condition
    name = f'test-{code}-{severity}-r{replicate}'
    path = root / (name + '.jsonl.gz')
    receipt = json.loads((root / (name + '.receipt.json')).read_text())
    expected = dict(status='COMPLETE', fingerprint=inventory['fingerprint'], split='test',
                    code=code, severity=severity, replicate=replicate)
    if name not in inventory['completed'] or any(receipt[k] != v for k, v in expected.items()):
        raise ValueError(f'Unexpected KAIST prediction receipt: {name}')
    if digest(path) != receipt['sha256']:
        raise ValueError(f'Changed KAIST prediction shard: {name}')
    image_map = {r['im_name'].replace('/', '_'): int(r['id']) for r in truth['images']}
    if set(image_map) != set(receipt['image_ids']) or len(image_map) != 2252:
        raise ValueError(f'Changed KAIST Reasonable support: {name}')
    with gzip.open(path, 'rt') as stream:
        images = [json.loads(line) for line in stream]
    if [image['image_id'] for image in images] != receipt['image_ids']:
        raise ValueError(f'Changed KAIST prediction order: {name}')
    rows = []
    for model in inventory['identity']['config']['expected_models']:
        detections = []
        for image in images:
            image_id = image_map[image['image_id']]
            prediction = image['predictions'][model]
            for box, score, label in zip(prediction['boxes'], prediction['scores'],
                                         prediction['labels'], strict=True):
                x1, y1, x2, y2 = box
                if label != 0 or x2 < x1 or y2 < y1:
                    raise ValueError(f'Invalid KAIST prediction geometry or class: {name}')
                detections.append(dict(image_id=image_id, category_id=1,
                                       bbox=[x1, y1, x2-x1, y2-y1], score=score))
        for subset, (ids, expected_targets) in SUBSETS.items():
            result = corrected_reasonable_mr(truth, detections, native_root=native_root,
                                             image_ids=list(ids))
            if result['eligible_gt'] != expected_targets or result['n_images'] != len(ids):
                raise ValueError(f'Changed KAIST Reasonable denominators: {name}, {subset}')
            rows.append(dict(condition=code, severity=severity, replicate=replicate,
                             model=model, subset=subset, images=len(ids), targets=expected_targets,
                             mr_percent=result['MR_percent']))
    print(f'{name}: Reasonable MR on all, day, and night subsets', flush=True)
    return rows, receipt['sha256']


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('native_root', type=Path, help='DeformCAT repository with KAIST evaluator')
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    root = args.campaign / 'inference/kaist/full'
    manifest = json.loads((root / 'manifest.json').read_text())
    config = manifest['identity']['config']
    if manifest['status'] != 'COMPLETE' or config['dataset'] != 'KAIST':
        raise ValueError('Complete KAIST inference campaign required')
    closed = args.campaign / 'statistics/kaist'
    prior = json.loads((closed / 'kaist_mr_protocol.json').read_text())
    native_files = args.native_root / 'evaluation_script'
    annotation = native_files / 'KAIST_annotation.json'
    if digest(annotation) != prior['annotation_sha256']:
        raise ValueError('KAIST Reasonable annotation identity changed')
    if any(digest(native_files / name) != checksum for name, checksum in prior['source'].items()):
        raise ValueError('KAIST evaluator identity changed')
    truth = json.loads(annotation.read_text())
    tasks = physical_conditions(CONDITIONS, [0, 1, 2])
    measurements = []
    hashes = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(analyze_shard, tasks, repeat(root), repeat(manifest), repeat(truth),
                           repeat(args.native_root))
        for (code, severity, replicate), (rows, checksum) in zip(tasks, results, strict=True):
            measurements.extend(rows)
            hashes[f'{code}-{severity}-r{replicate}'] = checksum
    with (closed / 'kaist_clean_reasonable_MR.csv').open() as stream:
        reference = {(row['model'], row['subset']): float(row['MR_percent'])
                     for row in csv.DictReader(stream)}
    clean = {(r['model'], r['subset']): r['mr_percent']
             for r in measurements if r['condition'] == 'CLEAN'}
    if clean.keys() != reference.keys() or any(
        not np.isclose(value, reference[key], atol=1e-10, rtol=0) for key, value in clean.items()
    ):
        raise ValueError('KAIST clean Reasonable MR differs from the archived result')
    summary = []
    for code, severity in CONDITIONS:
        for model in config['expected_models']:
            for subset in SUBSETS:
                runs = [r for r in measurements if r['condition'] == code
                        and r['model'] == model and r['subset'] == subset]
                row = runs[0].copy()
                row.pop('replicate')
                row.update(mr_percent=float(np.mean([r['mr_percent'] for r in runs])),
                           runs=len(runs))
                summary.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'kaist_miss_runs.csv', measurements)
    write_csv(args.out / 'kaist_misses.csv', summary)
    (args.out / 'kaist_miss_provenance.json').write_text(json.dumps(dict(
        annotation_sha256=prior['annotation_sha256'], evaluator_sha256=prior['source'],
        predictions_sha256=hashes, clean_reference_checks=len(clean),
        metric='Nine-point Reasonable MR using the corrected DeformCAT evaluator',
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()

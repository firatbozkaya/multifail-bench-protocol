"""Generate benchmark inputs and score detections in canonical coordinates."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from multifailbench.campaign.inference import restore_prediction, validate_prediction
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from multifailbench.evaluation.metrics import compute_ap_per_class
from multifailbench.evaluation.provenance import json_safe


def corrupt(args):
    rgb = cv2.imread(str(args.rgb), cv2.IMREAD_COLOR)
    thermal = cv2.imread(str(args.thermal), cv2.IMREAD_COLOR)
    if rgb is None or thermal is None or rgb.shape != thermal.shape:
        raise ValueError('Provide two readable images with matching dimensions')
    engine = MultiFailCorruptionEngine(sensor_id=args.dataset, replicate_id=args.realization)
    if (args.profile, args.severity) not in engine.list_all_conditions():
        raise ValueError('Unknown profile or unsupported severity')
    code = args.profile
    realization = args.realization
    if realization < 0 or code == 'CLEAN' and realization != 0:
        raise ValueError('Clean uses realization zero; corruption realization must be nonnegative')
    result = engine.apply(rgb, thermal, code, args.severity, image_id=f'{args.dataset}/{args.image_id}')
    infrared = cv2.cvtColor(cv2.cvtColor(result.thermal, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    arrays = {'rgb': result.rgb, 'ir': infrared}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, image in arrays.items():
        if not cv2.imwrite(str(args.out/f'{name}.png'), image):
            raise OSError(f'Could not write {name}.png')
    metadata = dict(dataset=args.dataset, image_id=args.image_id, profile=code, severity=args.severity,
                    realization=realization, corruption_seed=result.seed,
                    valid=[result.rgb_valid_flag, result.thermal_valid_flag],
                    pixel_hashes={name: hashlib.sha256(image.tobytes()).hexdigest()
                                  for name, image in arrays.items()})
    (args.out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


def score(args):
    truth, predictions, identities = [], [], set()
    opener = gzip.open if args.records.suffix == '.gz' else open
    with opener(args.records, 'rt') as stream:
        for line in stream:
            record = json.loads(line)
            if record['image_id'] in identities:
                raise ValueError('Repeated image identity in one evaluation shard')
            identities.add(record['image_id'])
            item = record['predictions'][args.model]
            predictions.append(validate_prediction(restore_prediction(item), args.classes))
            annotation = record['gt']
            target = restore_prediction(dict(annotation, scores=[1.0]*len(annotation['labels'])))
            validate_prediction(target, args.classes)
            truth.append(target)
    if not truth or args.classes < 1:
        raise ValueError('Provide at least one pair and a positive class count')
    result = compute_ap_per_class(predictions, truth, args.classes, include_zero_area_predictions=True)
    print(json.dumps(json_safe(result), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inventory = commands.add_parser('conditions', help='list the 117 logical conditions')
    inventory.set_defaults(action=lambda _: print(json.dumps(MultiFailCorruptionEngine().list_all_conditions())))
    inputs = commands.add_parser('corrupt', help='apply a condition to one image pair')
    for name in ['rgb', 'thermal', 'out']:
        inputs.add_argument(f'--{name}', type=Path, required=True)
    for name in ['dataset', 'image-id', 'profile']:
        inputs.add_argument(f'--{name}', required=True)
    inputs.add_argument('--severity', type=int, required=True)
    inputs.add_argument('--realization', type=int, default=0)
    inputs.set_defaults(action=corrupt)
    evaluation = commands.add_parser('score', help='score one model in one JSONL prediction shard')
    evaluation.add_argument('records', type=Path)
    evaluation.add_argument('--model', required=True)
    evaluation.add_argument('--classes', type=int, required=True)
    evaluation.set_defaults(action=score)
    args = parser.parse_args()
    args.action(args)


if __name__ == '__main__':
    main()

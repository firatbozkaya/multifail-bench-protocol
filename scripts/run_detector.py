"""Run a detector adapter on one matched benchmark split and condition."""
import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from multifailbench.campaign.geometry import normalized_targets
from multifailbench.campaign.inference import restore_prediction, validate_prediction
from multifailbench.corruptions.engine import MultiFailCorruptionEngine


def as_lists(values):
    return {key: value.tolist() for key, value in values.items()}


def indexed_files(directory):
    files = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
            if path.stem in files:
                raise ValueError(f'Multiple images for {path.stem} in {directory}')
            files[path.stem] = path
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    for field in ('rgb', 'thermal', 'labels', 'out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--adapter', required=True, help='Python module and callable, e.g. my_detector:predict')
    parser.add_argument('--model', required=True, help='ID for the predictions written by the adapter')
    parser.add_argument('--profile', required=True)
    parser.add_argument('--severity', type=int, required=True)
    parser.add_argument('--realization', type=int, choices=range(3), default=0)
    args = parser.parse_args()

    module, separator, function = args.adapter.partition(':')
    if not separator or args.out.suffix != '.gz':
        parser.error('Use module:callable and a .jsonl.gz output filename')
    predict = getattr(importlib.import_module(module), function)
    support = json.loads(args.support.read_text())
    ids = support['splits'][args.split]
    classes = len(support['names'])
    engine = MultiFailCorruptionEngine(sensor_id=support['dataset'], replicate_id=args.realization)
    if (args.profile, args.severity) not in engine.list_all_conditions() or (
            args.profile == 'CLEAN' and args.realization != 0):
        raise ValueError('Settings do not describe a supported physical condition')
    if not ids:
        raise ValueError('The selected split has no assigned image pairs')
    visible, infrared = indexed_files(args.rgb), indexed_files(args.thermal)
    for directory, values in ((args.rgb, visible), (args.thermal, infrared)):
        missing = set(ids) - values.keys()
        if missing:
            raise ValueError(f'{directory} is missing {len(missing)} IDs, including {min(missing)}')
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        temporary = Path(scratch)/'predictions.jsonl.gz'
        with gzip.open(temporary, 'wt') as output:
            for image_id in ids:
                rgb = cv2.imread(str(visible[image_id]), cv2.IMREAD_COLOR)
                thermal = cv2.imread(str(infrared[image_id]), cv2.IMREAD_COLOR)
                if rgb is None or thermal is None or rgb.shape != thermal.shape:
                    raise ValueError(f'Unreadable or unaligned image pair {image_id}')
                labels = (args.labels/f'{image_id}.txt').read_text()
                height, width = rgb.shape[:2]
                truth = normalized_targets(labels, width, height, classes)
                sample = engine.apply(rgb, thermal, args.profile, args.severity,
                                      image_id=f'{support["dataset"]}/{image_id}')
                grayscale = cv2.cvtColor(cv2.cvtColor(sample.thermal, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                hashes = {name: hashlib.sha256(image.tobytes()).hexdigest()
                          for name, image in [('rgb', sample.rgb), ('ir', grayscale)]}
                flags = [sample.rgb_valid_flag, sample.thermal_valid_flag]
                detections = validate_prediction(restore_prediction(predict(sample.rgb, grayscale, flags)), classes)
                record = dict(image_id=image_id, gt=as_lists(truth), pixel_hashes=hashes, valid=flags,
                              corruption_seed=sample.seed, predictions={args.model: as_lists(detections)})
                output.write(json.dumps(record, allow_nan=False)+'\n')
        args.out.hardlink_to(temporary)


if __name__ == '__main__':
    main()

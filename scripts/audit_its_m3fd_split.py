"""Audit the fixed M3FD partitions at dHash64 distances two through four."""

import argparse
from collections import Counter
import csv
import json
from itertools import combinations
from pathlib import Path

from multifailbench.campaign.cohort import build_components
from multifailbench.campaign.tasks import digest
from scripts.audit_near_duplicates import audit_archive


def cross_split_hits(records, split):
    membership = {image: subset for subset, ids in split['splits'].items() for image in ids}
    expected = sorted(membership)
    modes = sorted({row['modality'] for row in records})
    hashes = {
        mode: {row['image_id']: int(row['dhash64'], 16) for row in records
               if row['modality'] == mode}
        for mode in modes
    }
    if modes != ['ir', 'vis'] or any(sorted(values) != expected for values in hashes.values()):
        raise ValueError('Hash inventory does not match the fixed RGB–thermal partitions')
    hits = {distance: set() for distance in range(5)}
    for values in hashes.values():
        for (i, a), (j, b) in combinations(values.items(), 2):
            distance = (a ^ b).bit_count()
            if distance <= 4 and membership[i] != membership[j]:
                hits[distance].add(tuple(sorted((i, j))))
    return membership, hits


def audit(records, split):
    membership, hits = cross_split_hits(records, split)
    report = []
    for radius in (2, 3, 4):
        components = build_components(records, radius=radius)
        pairs = set().union(*(hits[d] for d in range(radius+1)))
        counts = Counter(tuple(sorted((membership[i], membership[j]))) for i, j in pairs)
        report.append(dict(
            hamming_radius=radius, components=len(components),
            largest_component=max(map(len, components)), cross_split_pairs=len(pairs),
            train_val_pairs=counts['train', 'val'], train_test_pairs=counts['test', 'train'],
            val_test_pairs=counts['test', 'val'],
        ))
        if radius == split['hash_radius']:
            archived = sorted(sorted(group) for groups in split['components'].values() for group in groups)
            if sorted(components) != archived or pairs:
                raise ValueError('Historical radius does not reproduce the archived disjoint groups')
    return report


def load_hash_records(split, *, hashes=None, archive=None):
    if hashes is not None:
        if digest(hashes) != split['hashes_sha256']:
            raise ValueError('Per-image hash record identity differs from the split manifest')
        return json.loads(hashes.read_text())
    report, records = audit_archive(archive, split, 'M3FD')
    if report['source_archive']['sha256'] != split['archive_sha256'] or report['summary']['issue_count']:
        raise ValueError('Decoded archive does not match the evaluated M3FD inputs')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('support', type=Path)
    parser.add_argument('out', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--hashes', type=Path, help='Original per-image hash manifest')
    source.add_argument('--archive', type=Path, help='Evaluated M3FD tar file')
    args = parser.parse_args()
    split = json.loads(args.support.read_text())
    rows = audit(load_hash_records(split, hashes=args.hashes, archive=args.archive), split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()

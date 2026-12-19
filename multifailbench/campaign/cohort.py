"""Deterministic visual-proxy components and whole-component train/val/test split.

Image similarity is not authenticated capture/sequence provenance.
"""
from collections import defaultdict
import hashlib


def build_components(records, radius=3):
    if isinstance(radius, bool) or not isinstance(radius, int) or not 0 <= radius <= 64:
        raise ValueError('Hamming radius must be an integer in [0,64]')
    hashes = {'vis': {}, 'ir': {}}
    for row in records:
        mode, iid = row['modality'], str(row['image_id'])
        if mode not in hashes or iid in hashes[mode]:
            raise ValueError('invalid or duplicate paired hash identity')
        value = int(row['dhash64'], 16)
        if not 0 <= value < 2**64:
            raise ValueError('dHash must fit 64 bits')
        hashes[mode][iid] = value
    if not hashes['vis'] or hashes['vis'].keys() != hashes['ir'].keys():
        raise ValueError('complete paired RGB/IR hashes required')
    parent = {i: i for i in hashes['vis']}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for mode in ('vis', 'ir'):
        previous = []
        for iid, value in sorted(hashes[mode].items()):
            for other, old in previous:
                if (value ^ old).bit_count() <= radius:
                    a, b = root(iid), root(other)
                    parent[max(a, b)] = min(a, b)
            previous.append((iid, value))
    groups = defaultdict(list)
    for iid in sorted(parent):
        groups[root(iid)].append(iid)
    return sorted(groups.values(), key=lambda g: g[0])


def split_components(components, labels_by_id, seed=42):
    groups = [tuple(sorted(g)) for g in components]
    ids = [i for g in groups for i in g]
    if any(not g for g in groups) or len(ids) != len(set(ids)):
        raise ValueError('components must be nonempty and disjoint')
    if set(ids) != set(labels_by_id):
        raise ValueError('labels must cover exactly the component IDs')
    classes = set(c for i in ids for c in labels_by_id[i])
    group_classes = {g: set(c for i in g for c in labels_by_id[i]) for g in groups}
    if not classes or any(sum(c in group_classes[g] for g in groups) < 3 for c in classes):
        raise ValueError('class coverage requires at least three independent components per class')
    names = ('train', 'val', 'test')
    target = dict(zip(names, [len(ids) * .7, len(ids) * .1, len(ids) * .2]))
    assigned = {s: [] for s in names}
    sizes = dict.fromkeys(names, 0)
    ordered = sorted(groups, key=lambda g: (-len(g), hashlib.sha256(
        (str(seed) + ':' + ','.join(g)).encode()).hexdigest()))
    for group in ordered:
        dest = min(names, key=lambda s: (
            ((sizes[s] + len(group) - target[s])**2 - (sizes[s] - target[s])**2) / target[s],
            names.index(s)))
        assigned[dest].append(group)
        sizes[dest] += len(group)

    def coverage(subset):
        return set(c for g in assigned[subset] for c in group_classes[g])

    # Repair missing classes only by moving complete components whose donor
    # retains every class. Never split a component to force target proportions.
    for subset in names:
        for missing in sorted(classes - coverage(subset)):
            candidates = []
            for donor in names:
                if donor == subset:
                    continue
                for g in assigned[donor]:
                    remaining = set(c for h in assigned[donor] if h != g for c in group_classes[h])
                    if missing in group_classes[g] and remaining == classes:
                        cost = abs(sizes[subset]+len(g)-target[subset])+abs(sizes[donor]-len(g)-target[donor])
                        candidates.append((cost, g, donor))
            if not candidates:
                raise ValueError('cannot achieve class coverage without splitting components')
            _, group, donor = min(candidates)
            assigned[donor].remove(group)
            assigned[subset].append(group)
            sizes[donor] -= len(group)
            sizes[subset] += len(group)
    assert all(coverage(s) == classes for s in names)
    return dict(schema_version=2, seed=seed, grouping='visual-similarity proxies; not authenticated sequences',
                target_proportions=dict(zip(names, [.7, .1, .2])),
                splits={s: sorted(i for g in assigned[s] for i in g) for s in names},
                components={s: [list(g) for g in sorted(assigned[s])] for s in names},
                counts=sizes, class_coverage={s: sorted(coverage(s)) for s in names})

"""Read-only, archive-based cross-split dHash candidate audit (no extraction).

Four independent 16-bit buckets guarantee retrieval for distance <=3: at most
three differing bits cannot affect all four blocks. The exact 64-bit Hamming
distance filters bucket collisions. A perceptual match alone proves neither
duplicate pixels nor common capture/sequence provenance.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import cv2
import numpy as np


def dhash64(image):
    """9x8 INTER_AREA grayscale; left < right; row-major bits, first at MSB."""
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        image = cv2.cvtColor(image, code)
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    result = 0
    for bit in (small[:, 1:] > small[:, :-1]).ravel():
        result = (result << 1) | int(bit)
    return result


class HammingIndex:
    """Exact radius <=3 lookup through four disjoint 16-bit hash blocks."""
    def __init__(self, radius=3):
        if not 0 <= radius <= 3:
            raise ValueError("four-block index requires radius between 0 and 3")
        self.radius = radius
        self.buckets = defaultdict(list)
        self.values = {}

    def add(self, value, key):
        if key in self.values:
            raise ValueError(f"duplicate index key: {key}")
        self.values[key] = value
        for block in range(4):
            self.buckets[block, (value >> (16 * block)) & 0xffff].append(key)

    def query(self, value):
        keys = set()
        for block in range(4):
            keys.update(self.buckets.get((block, (value >> (16 * block)) & 0xffff), ()))
        for key in sorted(keys):
            distance = (value ^ self.values[key]).bit_count()
            if distance <= self.radius:
                yield key, distance


def split_membership(split):
    membership = {}
    for subset, ids in split["splits"].items():
        for iid in ids:
            if iid in membership:
                raise ValueError(f"image ID {iid!r} belongs to multiple splits or repeats")
            membership[iid] = subset
    return membership


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_archive(archive, split, dataset, radius=3):
    """Return JSON-compatible report and per-image hashes without modifying data."""
    archive = Path(archive)
    membership = split_membership(split)
    indices = {mode: HammingIndex(radius) for mode in ("vis", "ir")}
    records = []
    seen = set()
    issues = []
    candidates = {}
    counts = Counter()
    with tarfile.open(archive, "r|*") as source:
        for member in source:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or len(path.parts) != 3 or path.parts[1] not in indices):
                continue
            modality, iid = path.parts[1], path.stem
            counts[modality] += 1
            identity = modality, iid
            if identity in seen:
                issues.append({"kind": "duplicate_archive_identity", "modality": modality,
                               "image_id": iid, "member": member.name})
                continue
            seen.add(identity)
            if iid not in membership:
                issues.append({"kind": "not_in_split", "modality": modality, "image_id": iid})
                continue
            with source.extractfile(member) as image_file:
                encoded = image_file.read()
            decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is None:
                issues.append({"kind": "decode_failure", "modality": modality, "image_id": iid})
                continue
            value = dhash64(decoded)
            pixel_digest = hashlib.sha256()
            pixel_digest.update(str((decoded.shape, decoded.dtype.str)).encode("ascii"))
            pixel_digest.update(decoded.tobytes())
            record = {"image_id": iid, "split": membership[iid], "modality": modality,
                      "member": member.name, "dhash64": f"{value:016x}",
                      "encoded_sha256": hashlib.sha256(encoded).hexdigest(),
                      "decoded_sha256": pixel_digest.hexdigest(),
                      "shape": list(decoded.shape), "dtype": decoded.dtype.str}
            for previous_key, distance in indices[modality].query(value):
                previous = records[previous_key]
                if previous["split"] == record["split"]:
                    continue
                ids = tuple(sorted((iid, previous["image_id"])))
                pair = candidates.setdefault(ids, {
                    "image_ids": list(ids), "splits": [membership[key] for key in ids],
                    "modalities": [], "classification": "perceptual_candidate_only",
                    "sequence_or_scene_provenance": "unavailable"})
                same_pixels = previous["decoded_sha256"] == record["decoded_sha256"]
                pair["modalities"].append({"modality": modality, "hamming_distance": distance,
                    "encoded_bytes_equal": previous["encoded_sha256"] == record["encoded_sha256"],
                    "decoded_pixels_equal": same_pixels})
                if same_pixels:
                    pair["classification"] = "proven_decoded_pixel_duplicate"
            indices[modality].add(value, len(records))
            records.append(record)
    for iid in sorted(membership):
        for modality in indices:
            if (modality, iid) not in seen:
                issues.append({"kind": "missing_image", "modality": modality, "image_id": iid})
    pairs = [candidates[key] for key in sorted(candidates)]
    affected = set()
    test_train = set()
    by_splits = Counter()
    by_modality = Counter()
    for pair in pairs:
        pair["modalities"].sort(key=lambda item: item["modality"])
        by_splits["--".join(sorted(pair["splits"]))] += 1
        by_modality.update(item["modality"] for item in pair["modalities"])
        for iid, subset in zip(pair["image_ids"], pair["splits"]):
            if subset == "test":
                affected.add(iid)
                if "train" in pair["splits"]:
                    test_train.add(iid)
    report = {
        "schema_version": 1, "dataset": dataset,
        "status": "CANDIDATE_SCAN_COMPLETE_PROVENANCE_UNVERIFIED",
        "source_archive": {"path": str(archive.resolve()), "bytes": archive.stat().st_size,
                           "sha256": file_sha256(archive)},
        "split_sha256_canonical_json": hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
        "software": {"opencv": cv2.__version__, "numpy": np.__version__},
        "method": {"hash": "dHash64", "grayscale": "OpenCV decoded unchanged; BGR/BGRA to gray",
            "resize": "9x8 INTER_AREA", "comparison": "left < right",
            "bit_order": "row major; first comparison is most significant bit",
            "hamming_radius": radius, "lookup": "four disjoint 16-bit exact buckets, then popcount",
            "scope": "same modality, different declared splits only",
            "decoded_equality": "SHA256 of shape/dtype descriptor plus unchanged decoded pixel bytes",
            "interpretation": "dHash proximity is a candidate, not proof of duplicate/sequence identity",
            "provenance": "No verified capture/sequence/scene grouping supplied; numeric ID blocks are not scene evidence",
            "modifications": "none; archive read without extraction; splits and training untouched"},
        "summary": {"declared_split_counts": dict(Counter(membership.values())),
            "archive_image_counts": dict(counts), "decoded_image_count": len(records),
            "cross_split_candidate_image_pairs": len(pairs),
            "candidate_pairs_by_split": dict(sorted(by_splits.items())),
            "candidate_modality_matches": dict(sorted(by_modality.items())),
            "proven_decoded_pixel_duplicate_image_pairs": sum(
                pair["classification"] == "proven_decoded_pixel_duplicate" for pair in pairs),
            "affected_test_image_count": len(affected),
            "test_images_with_train_candidates": len(test_train), "issue_count": len(issues)},
        "affected_test_image_ids": sorted(affected),
        "test_image_ids_with_train_candidates": sorted(test_train),
        "candidate_pairs": pairs, "issues": issues}
    return report, sorted(records, key=lambda item: (item["modality"], item["image_id"]))


def _components(image_ids, pairs, prefix):
    """Deterministic connected components, including nodes with no edges."""
    parent = {iid: iid for iid in image_ids}

    def root(iid):
        while parent[iid] != iid:
            parent[iid] = parent[parent[iid]]
            iid = parent[iid]
        return iid

    for pair in pairs:
        a, b = pair["image_ids"]
        if a in parent and b in parent:
            ra, rb = root(a), root(b)
            parent[max(ra, rb)] = min(ra, rb)
    groups = defaultdict(list)
    for iid in sorted(parent):
        groups[root(iid)].append(iid)
    clusters = [{"cluster_id": f"{prefix}_{number:04d}", "image_ids": ids, "size": len(ids)}
                for number, ids in enumerate(sorted(groups.values(), key=lambda ids: ids[0]))]
    mapping = {iid: group["cluster_id"] for group in clusters for iid in group["image_ids"]}
    return clusters, mapping


def build_test_clusters(records, split, cross_split_report, radius=3):
    """Visual-similarity proxy components; never infer physical scenes/sequences."""
    membership = split_membership(split)
    test_ids = {iid for iid, subset in membership.items() if subset == "test"}
    excluded = set(cross_split_report["affected_test_image_ids"])
    if not excluded <= test_ids:
        raise ValueError("excluded image IDs are not in test")
    hashes = {}
    for record in records:
        iid, mode = record["image_id"], record["modality"]
        if iid not in test_ids or mode not in ("vis", "ir"):
            continue
        if record["split"] != "test":
            raise ValueError(f"hash split disagrees with declared split for {iid}")
        if (mode, iid) in hashes:
            raise ValueError(f"duplicate hash identity: {mode}/{iid}")
        value = int(record["dhash64"], 16)
        if not 0 <= value < 1 << 64:
            raise ValueError("dHash must fit 64 bits")
        hashes[mode, iid] = value
    missing = {(mode, iid) for mode in ("vis", "ir") for iid in test_ids} - hashes.keys()
    if missing:
        raise ValueError(f"missing test hashes: {sorted(missing)[:5]}")
    candidates = {}
    modality_counts = Counter()
    for mode in ("vis", "ir"):
        index = HammingIndex(radius)
        for iid in sorted(test_ids):
            value = hashes[mode, iid]
            for previous, distance in index.query(value):
                ids = tuple(sorted((iid, previous)))
                pair = candidates.setdefault(ids, {"image_ids": list(ids), "modalities": []})
                pair["modalities"].append({"modality": mode, "hamming_distance": distance})
                modality_counts[mode] += 1
            index.add(value, iid)
    pairs = [candidates[key] for key in sorted(candidates)]
    for pair in pairs:
        pair["modalities"].sort(key=lambda item: item["modality"])
    clusters, mapping = _components(test_ids, pairs, "test_proxy")
    retained = test_ids - excluded
    subset_clusters, subset_mapping = _components(retained, pairs, "retained_proxy")
    return {
        "schema_version": 1, "status": "VISUAL_SIMILARITY_PROXY_ONLY",
        "method": {"hash": "dHash64", "hamming_radius": radius,
            "edge": "same-modality test-image hashes within radius in either vis or ir",
            "cluster": "undirected connected component; all test IDs included, including singletons",
            "cluster_id_order": "components ordered by their lexicographically smallest image ID",
            "bootstrap_role": "visual-similarity proxy resampling units; not verified scenes",
            "limitations": "Transitive paths can join images farther than radius; appearance similarity does not establish capture/sequence identity; true dependence may cross proxy components",
            "conservative_subset_rule": "remove every test ID with any train or validation candidate in the cross-split report; recompute components on retained-only induced graph",
            "modifications": "none; existing hash/split/report files read only; no redecoding or split rewriting"},
        "summary": {"test_image_count": len(test_ids), "test_cluster_count": len(clusters),
            "largest_test_cluster_size": max((c["size"] for c in clusters), default=0),
            "singleton_cluster_count": sum(c["size"] == 1 for c in clusters),
            "within_test_candidate_image_pairs": len(pairs),
            "candidate_modality_matches": dict(sorted(modality_counts.items())),
            "excluded_test_image_count": len(excluded), "conservative_test_image_count": len(retained)},
        "image_to_cluster": mapping, "clusters": clusters,
        "within_test_candidate_pairs": pairs,
        "conservative_subset": {"excluded_image_ids": sorted(excluded), "image_ids": sorted(retained),
            "image_count": len(retained), "cluster_count": len(subset_clusters),
            "largest_cluster_size": max((c["size"] for c in subset_clusters), default=0),
            "image_to_cluster": subset_mapping, "clusters": subset_clusters}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--dataset", default="M3FD")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-output", type=Path)
    parser.add_argument("--within-test", action="store_true")
    parser.add_argument("--hash-input", type=Path)
    parser.add_argument("--cross-split-report", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.within_test:
        if not args.hash_input or not args.cross_split_report:
            parser.error("--within-test requires --hash-input and --cross-split-report")
        split = json.loads(args.split.read_text())
        cross_report = json.loads(args.cross_split_report.read_text())
        if file_sha256(args.split) != cross_report["source_split"]["sha256"]:
            parser.error("cross-split report and supplied split fingerprints differ")
        report = build_test_clusters(json.loads(args.hash_input.read_text()), split, cross_report)
        report["dataset"] = args.dataset
        report["sources"] = {name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for name, path in (("hash_manifest", args.hash_input), ("split", args.split),
                               ("cross_split_report", args.cross_split_report))}
        report["script_sha256"] = file_sha256(Path(__file__))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["summary"], indent=2), flush=True)
        print(json.dumps({"conservative_cluster_count": report["conservative_subset"]["cluster_count"],
            "conservative_largest_cluster_size": report["conservative_subset"]["largest_cluster_size"]}), flush=True)
        return
    if not args.archive or not args.hash_output:
        parser.error("archive audit requires --archive and --hash-output")
    report, hashes = audit_archive(args.archive, json.loads(args.split.read_text()), args.dataset)
    report["source_split"] = {"path": str(args.split.resolve()), "sha256": file_sha256(args.split)}
    for path, result in ((args.output, report), (args.hash_output, hashes)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Detection metrics on score-ordered COCO matches."""

import numpy as np


CONFIDENCE_EDGES = np.linspace(0, 1, 16)


def retained_matches(evaluator):
    """Return scores and matched annotation IDs in evaluator order."""
    scores, annotation_ids = [], []
    for image in evaluator.evalImgs:
        if image is None:
            continue
        keep = ~image['dtIgnore'][0]
        scores.extend(np.asarray(image['dtScores'])[keep])
        annotation_ids.extend(image['dtMatches'][0, keep].astype(int))
    return np.asarray(scores), np.asarray(annotation_ids, dtype=int)


def reliability_bins(scores, matched):
    bins = np.minimum(np.searchsorted(CONFIDENCE_EDGES, scores, side='right') - 1, 14)
    return (
        np.bincount(bins, minlength=15),
        np.bincount(bins, weights=scores, minlength=15),
        np.bincount(bins, weights=matched, minlength=15),
    )


def detection_operating_point(scores, matched, image_count, target_count):
    """Summarize retained boxes, including coverage of the original targets."""
    positives = int(matched.sum())
    candidates = len(scores)
    recall = positives / target_count if target_count else None
    count, confidence, correct = reliability_bins(scores, matched)
    return dict(
        candidates=candidates, true_positives=positives, false_positives=candidates-positives,
        fppi=(candidates-positives) / image_count,
        recall_percent=100 * recall if recall is not None else None,
        miss_percent=100 * (1 - recall) if recall is not None else None,
        precision_percent=100 * positives / candidates if candidates else None,
        ece_percent=100 * np.abs(confidence-correct).sum() / candidates if candidates else None,
        brier=float(np.square(scores-matched).mean()) if candidates else None,
    )


def fppi_prefixes(scores, matched, image_count, budgets):
    """Find the largest tied-score prefix within each supported FPPI budget."""
    order = np.argsort(-scores, kind='stable')
    scores, matched = scores[order], matched[order]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True]) + 1 if scores.size else []
    ends = np.asarray([0, *ends], dtype=int)
    fppi = np.r_[0, np.cumsum(~matched)][ends] / image_count
    prefixes = np.searchsorted(fppi, budgets, side='right') - 1
    return scores, matched, ends[prefixes], np.asarray(budgets) <= fppi[-1]

"""Pure NumPy box suppression shared by audited decision-fusion rules."""
from typing import Tuple
import numpy as np


def standard_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_thresh: float = 0.55) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-aware Non-Maximum Suppression (NMS) for Late Fusion."""
    if len(boxes) == 0:
        return boxes, scores, labels
    keep_boxes, keep_scores, keep_labels = [], [], []
    for c in np.unique(labels):
        mask = labels == c
        b_c = boxes[mask]
        s_c = scores[mask]
        order = np.argsort(-s_c)
        b_c = b_c[order]
        s_c = s_c[order]
        while len(b_c) > 0:
            keep_boxes.append(b_c[0])
            keep_scores.append(s_c[0])
            keep_labels.append(c)
            if len(b_c) == 1:
                break
            x1 = np.maximum(b_c[0, 0], b_c[1:, 0])
            y1 = np.maximum(b_c[0, 1], b_c[1:, 1])
            x2 = np.minimum(b_c[0, 2], b_c[1:, 2])
            y2 = np.minimum(b_c[0, 3], b_c[1:, 3])
            inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
            area0 = (b_c[0, 2] - b_c[0, 0]) * (b_c[0, 3] - b_c[0, 1])
            areas = (b_c[1:, 2] - b_c[1:, 0]) * (b_c[1:, 3] - b_c[1:, 1])
            iou = inter / np.maximum(area0 + areas - inter, 1e-6)
            rem = iou < iou_thresh
            b_c = b_c[1:][rem]
            s_c = s_c[1:][rem]
    return (
        np.array(keep_boxes, dtype=np.float32),
        np.array(keep_scores, dtype=np.float32),
        np.array(keep_labels, dtype=np.int64),
    )

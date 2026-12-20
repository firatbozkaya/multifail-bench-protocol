"""Reference detection evaluation and compatibility helpers.

The current pipeline uses COCO matching/accumulation and the paired analysis
primitives in evaluation.paired. Compatibility helpers below retain historical
keys, with explicitly defined missing-data and signed-interaction semantics.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import stats


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Computes pairwise IoU matrix between boxes1 [N, 4] and boxes2 [M, 4] in (x1, y1, x2, y2) format.
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = np.maximum(0.0, (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1]))
    area2 = np.maximum(0.0, (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1]))

    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0).astype(np.float32)


def _evaluate_detections(predictions, ground_truths, num_classes, iou_threshold=.50, ap50_only=False, *,
                         include_zero_area_predictions=False, accumulate=True):
    """Build and evaluate the reference COCO object used by points and resampling."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if len(predictions) != len(ground_truths):
        raise ValueError("Predictions and ground truths must have identical lengths")
    if not predictions or num_classes < 1:
        raise ValueError("At least one image and one category are required")
    for pred, gt in zip(predictions, ground_truths):
        for record, is_pred in ((pred, True), (gt, False)):
            boxes=np.asarray(record['boxes']); labels=np.asarray(record['labels'])
            if boxes.ndim != 2 or boxes.shape[1] != 4 or labels.ndim != 1 or len(boxes)!=len(labels):
                raise ValueError("Boxes and labels must have matching shapes and lengths")
            if not np.isfinite(boxes).all() or not np.isfinite(labels).all() or np.any(labels!=labels.astype(int)):
                raise ValueError("Nonfinite coordinates or noninteger labels")
            if is_pred and (np.asarray(record['scores']).shape != (len(boxes),)):
                raise ValueError("Scores must match boxes")
    images, annotations, detections = [], [], []
    aid = 1
    for image_id, (pred, gt) in enumerate(zip(predictions, ground_truths), 1):
        images.append(dict(id=image_id))
        for box, label in zip(gt['boxes'], gt['labels']):
            x1,y1,x2,y2=map(float, box); w,h=x2-x1,y2-y1
            if not 0 <= int(label) < num_classes or w <= 0 or h <= 0:
                raise ValueError("Invalid ground-truth class or box")
            annotations.append(dict(id=aid,image_id=image_id,category_id=int(label),
                bbox=[x1,y1,w,h],area=w*h,iscrowd=0)); aid+=1
        for box, score, label in zip(pred['boxes'], pred['scores'], pred['labels']):
            x1,y1,x2,y2=map(float,box)
            if not 0 <= int(label) < num_classes or not np.isfinite([*box,score]).all():
                raise ValueError("Invalid detection")
            if include_zero_area_predictions and (x2<x1 or y2<y1):raise ValueError('Reversed strict COCO prediction')
            valid_extent=(x2>=x1 and y2>=y1) if include_zero_area_predictions else (x2>x1 and y2>y1)
            if valid_extent:
                detections.append(dict(image_id=image_id, category_id=int(label),
                    bbox=[x1,y1,x2-x1,y2-y1], score=float(score)))
    with contextlib.redirect_stdout(io.StringIO()):
        coco=COCO(); coco.dataset=dict(images=images, annotations=annotations,
            categories=[dict(id=i,name=str(i)) for i in range(num_classes)],info={})
        coco.createIndex()
        if detections:
            dt=coco.loadRes(detections)
        else:
            dt=COCO(); dt.dataset=dict(images=images, annotations=[],categories=coco.dataset['categories']); dt.createIndex()
        ev=COCOeval(coco,dt,'bbox')
        if ap50_only:
            if iou_threshold!=.50:raise ValueError('AP50-only requires IoU.50')
            ev.params.iouThrs=np.array([.50])
            ev.params.areaRng=[ev.params.areaRng[0]]
            ev.params.areaRngLbl=['all']
            ev.params.maxDets=[100]
        ev.evaluate()
        if accumulate:
            ev.accumulate()
    return ev


def prepare_ap50_resampling(predictions, ground_truths, num_classes, *, include_zero_area_predictions=False):
    """Cache per-image COCO matches; recompute pooled AP with reference accumulate.

    Matching within an image is unchanged by a bootstrap draw. Each occurrence of
    a resampled image gets a distinct evaluation position, including repeats.
    Stable score ordering follows draw order, exactly as fresh COCO evaluation.
    This callable is sequential and must not be shared between worker threads.
    The default preserves historical positive-box filtering. The controlled
    campaign passes include_zero_area_predictions=True for strict COCO FP counts.
    """
    import contextlib
    import copy
    import io
    evaluator = _evaluate_detections(predictions, ground_truths, num_classes, ap50_only=True,
                                     include_zero_area_predictions=include_zero_area_predictions)
    matches = evaluator.evalImgs
    n_images = len(predictions)

    def statistic(indices):
        positions = np.asarray(indices)
        if positions.ndim != 1 or not len(positions) or np.any(positions != positions.astype(int)) or np.any(positions < 0) or np.any(positions >= n_images):
            raise ValueError('Nonempty valid resampling indices required')
        positions = positions.astype(int)
        evaluator.evalImgs = [matches[category * n_images + i]
                              for category in range(num_classes) for i in positions]
        evaluator.params.imgIds = list(range(1, len(positions) + 1))
        evaluator._paramsEval = copy.deepcopy(evaluator.params)
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.accumulate()
        precision = evaluator.eval['precision']
        valid = precision[precision >= 0]
        return float(valid.mean() * 100) if valid.size else float('nan')

    return statistic


def compute_ap_per_class(predictions, ground_truths, num_classes, iou_threshold=0.50, *, ap50_only=False, include_zero_area_predictions=False):
    """Reference COCO evaluator, maxDets=100; legacy AP_S/M/L are AP50.

    Standard scale AP across IoU .50:.95 is exposed separately as AP_S_50_95 etc.
    AP50-only resampling omits scale/multi-IoU metrics and evaluates area=all/maxDets100.
    include_zero_area_predictions=True retains degenerate proposals as COCO FPs;
    the legacy default excludes them and remains available for sensitivity.
    Scores use percent units. Undefined metrics are NaN, never invented zeros.
    """
    ev = _evaluate_detections(predictions, ground_truths, num_classes, iou_threshold, ap50_only,
                              include_zero_area_predictions=include_zero_area_predictions)
    precision=ev.eval['precision'] # IoU, recall, category, area, maxDets
    tidx=int(np.argmin(abs(ev.params.iouThrs-iou_threshold)))
    def mean(v):
        v=v[v>=0]; return float(v.mean()*100) if v.size else float('nan')
    class_ap={i:mean(precision[tidx,:,i,0,-1]) for i in range(num_classes)
              if np.any(precision[tidx,:,i,0,-1]>=0)}
    total_gt=sum(len(g['boxes']) for g in ground_truths)
    # Read exactly the same COCO matches used for AP (area=all, maxDets=100).
    total_tp=sum(int(((e['dtMatches'][tidx]>0)&~e['dtIgnore'][tidx]).sum())
        for e in ev.evalImgs if e is not None and e['aRng']==ev.params.areaRng[0])
    out=dict(mAP_50=mean(precision[tidx,:,:,0,-1]),mAP_50_95=None if ap50_only else mean(precision[:,:,:,0,-1]),
        overall_fnr=100*(1-total_tp/total_gt) if total_gt else float('nan'),
        ap50_per_class=class_ap,per_class_ap50=class_ap)
    for k,a in [('S',1),('M',2),('L',3)]:
        out['AP_'+k]=None if ap50_only else mean(precision[tidx,:,:,a,-1])
        out['AP_'+k+'_50_95']=None if ap50_only else mean(precision[:,:,:,a,-1])
    out['mean_ap']=out['mAP_50']
    detection_scores=[]; detection_correct=[]
    for e in ev.evalImgs:
        if e is None or e['aRng']!=ev.params.areaRng[0]:continue
        keep=~e['dtIgnore'][tidx]
        detection_scores.extend(np.asarray(e['dtScores'])[keep].tolist())
        detection_correct.extend((e['dtMatches'][tidx][keep]>0).astype(float).tolist())
    scores=np.asarray(detection_scores);correct=np.asarray(detection_correct)
    if len(scores) and (np.any(scores<0) or np.any(scores>1)):
        raise ValueError('ECE requires confidence scores in [0,1]')
    ece=0.
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask=(scores>=lo)&(scores<=hi if hi==1 else scores<hi)
        if mask.any():ece+=mask.mean()*abs(scores[mask].mean()-correct[mask].mean())
    out['ECE']=float(100*ece) if len(scores) else None
    out['ECE_definition']='15 equal-width bins, IoU0.50 class-aware COCO matching, maxDets100; undefined if no predictions'
    return out


def compute_compound_interaction_metrics(
    ap_clean: float,
    ap_single_a: float,
    ap_single_b: float,
    ap_compound_ab: float,
) -> Dict[str, Optional[float]]:
    """
    Quantifies whether simultaneous dual-sensor failure (A + B) causes super-additive
    catastrophic collapse or sub-additive redundancy buffering.
    """
    from .paired import interaction
    contrast = interaction(ap_clean, ap_single_a, ap_single_b, ap_compound_ab)
    expected_add = ap_single_a + ap_single_b - ap_clean
    expected_mult = ap_single_a * ap_single_b / ap_clean if ap_clean > 0 else None
    delta_add, delta_mult = contrast['additive'], contrast['multiplicative']
    return {
        "ap_clean": float(ap_clean),
        "ap_single_a": float(ap_single_a),
        "ap_single_b": float(ap_single_b),
        "ap_compound_ab": float(ap_compound_ab),
        "expected_additive_ap": float(expected_add),
        "expected_multiplicative_ap": expected_mult,
        "delta_add": float(delta_add),
        "delta_mult": delta_mult,
        "delta_additive_synergy": float(delta_add),
        "delta_multiplicative_synergy": delta_mult,
    }


def compute_ranking_stability_and_regret(
    clean_scores: Dict[str, float],
    target_scores: Dict[str, float],
) -> Dict[str, Any]:
    """
    Computes Kendall's tau, Spearman's rho, Rank Reversal Rate, and Model Selection Regret.
    Selection Regret = max_m Target(m) - Target(argmax_m Clean(m)).
    """
    if not clean_scores or clean_scores.keys()!=target_scores.keys():raise ValueError('Identical nonempty model sets required')
    models = sorted(clean_scores.keys())
    c_vec = np.array([clean_scores[m] for m in models], dtype=np.float64)
    t_vec = np.array([target_scores[m] for m in models], dtype=np.float64)

    if not np.isfinite(c_vec).all() or not np.isfinite(t_vec).all():raise ValueError('Finite scores required')
    if np.ptp(c_vec)==0 or np.ptp(t_vec)==0:
        tau, tau_p = None, None
        rho, rho_p = None, None
    else:
        tau, tau_p = stats.kendalltau(c_vec, t_vec)
        rho, rho_p = stats.spearmanr(c_vec, t_vec)

    clean_winner = models[int(np.argmax(c_vec))]
    target_winner = models[int(np.argmax(t_vec))]
    selection_regret = float(np.max(t_vec) - target_scores[clean_winner])

    # Pairwise rank reversal rate
    n = len(models)
    reversals, pairs = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            pairs += 1
            if (c_vec[i] - c_vec[j]) * (t_vec[i] - t_vec[j]) < 0:
                reversals += 1

    rev_rate = float(reversals / max(1, pairs))
    return {
        "kendall_tau": float(tau) if tau is not None and np.isfinite(tau) else None,
        "kendall_p": float(tau_p) if tau_p is not None and np.isfinite(tau_p) else None,
        "spearman_rho": float(rho) if rho is not None and np.isfinite(rho) else None,
        "spearman_p": float(rho_p) if rho_p is not None and np.isfinite(rho_p) else None,
        "pairwise_reversal_rate": rev_rate,
        "pairwise_reversal_rate_pct": rev_rate * 100.0,
        "clean_winner_model": clean_winner,
        "target_winner_model": target_winner,
        "model_selection_regret": selection_regret,
    }


def bootstrap_scene_confidence_interval(
    scene_metric_values: np.ndarray,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
    n_boot: Optional[int] = None,
) -> Dict[str, float]:
    """
    Bootstrap the mean of supplied scalar observations; not pooled detection AP.
    Capture-group identity must be established by the caller. For AP use
    evaluation.paired.cluster_bootstrap with dataset-level accumulation.
    """
    if n_boot is not None:
        n_resamples = int(n_boot)
    rng = np.random.default_rng(seed)
    vals = np.asarray(scene_metric_values, dtype=np.float64)
    n = len(vals)
    if n == 0 or not np.isfinite(vals).all() or vals.ndim!=1 or n_resamples<2 or not 0<ci_level<1:
        raise ValueError('Finite nonempty scalar observations, >=2draws and valid confidence required')
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = vals[indices].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    ci_low = float(np.percentile(boot_means, 100.0 * alpha))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    return {
        "mean": float(vals.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "half_width": float((ci_high - ci_low) / 2.0),
        "std_err": float(boot_means.std(ddof=1)),
    }


def compute_tide_error_decomposition(
    predictions: List[Dict[str, np.ndarray]],
    ground_truths: List[Dict[str, np.ndarray]],
    fg_iou_thr: float = 0.50,
    bg_iou_thr: float = 0.10,
) -> Dict[str, float]:
    """
    Historical custom box-error counts; NOT the official TIDE oracle/dAP algorithm.
    This compatibility name is retained for old callers and is not used by the
    corrected benchmark. The five heuristic categories are:
      - `E_cls`: Correct localization (IoU >= fg_iou_thr) with wrong class label (pred_label != gt_label).
      - `E_loc`: Correct class label (pred_label == gt_label) with poor localization (bg_iou_thr <= IoU < fg_iou_thr).
      - `E_dup`: Correct class label and IoU >= fg_iou_thr with a GT box already matched by a higher-scoring prediction.
      - `E_bkg`: Background false positive (max IoU with any GT box < bg_iou_thr, or wrong class & IoU < fg_iou_thr).
      - `E_miss`: Unmatched ground-truth boxes not detected by any true positive or localization/classification match.
    Fractions normalize raw error counts. They do not decompose AP loss.
    """
    n_cls_err = 0
    n_loc_err = 0
    n_dup_err = 0
    n_bkg_err = 0
    n_miss_err = 0
    n_tp = 0

    for pred, gt in zip(predictions, ground_truths):
        p_boxes = pred.get("boxes", np.zeros((0, 4), dtype=np.float32))
        p_scores = pred.get("scores", np.zeros((0,), dtype=np.float32))
        p_labels = pred.get("labels", np.zeros((0,), dtype=np.int64))
        g_boxes = gt.get("boxes", np.zeros((0, 4), dtype=np.float32))
        g_labels = gt.get("labels", np.zeros((0,), dtype=np.int64))

        if len(g_boxes) == 0:
            n_bkg_err += len(p_boxes)
            continue
        if len(p_boxes) == 0:
            n_miss_err += len(g_boxes)
            continue

        order = np.argsort(-p_scores)
        p_boxes = p_boxes[order]
        p_labels = p_labels[order]

        ious = compute_iou_matrix(p_boxes, g_boxes)
        matched_gt_tp = np.zeros(len(g_boxes), dtype=bool)
        covered_gt_any = np.zeros(len(g_boxes), dtype=bool)

        for p_i in range(len(p_boxes)):
            pl = int(p_labels[p_i])
            iou_row = ious[p_i]
            best_gt_all = int(np.argmax(iou_row))
            max_iou_all = float(iou_row[best_gt_all])

            same_cls_mask = (g_labels == pl)
            if np.any(same_cls_mask):
                same_cls_indices = np.where(same_cls_mask)[0]
                best_rel = int(np.argmax(iou_row[same_cls_indices]))
                best_gt_same = int(same_cls_indices[best_rel])
                max_iou_same = float(iou_row[best_gt_same])
            else:
                best_gt_same = -1
                max_iou_same = 0.0

            if max_iou_same >= fg_iou_thr:
                if not matched_gt_tp[best_gt_same]:
                    matched_gt_tp[best_gt_same] = True
                    covered_gt_any[best_gt_same] = True
                    n_tp += 1
                else:
                    n_dup_err += 1
            elif max_iou_all >= fg_iou_thr and int(g_labels[best_gt_all]) != pl:
                n_cls_err += 1
                covered_gt_any[best_gt_all] = True
            elif max_iou_same >= bg_iou_thr:
                if best_gt_same >= 0 and matched_gt_tp[best_gt_same]:
                    n_dup_err += 1
                else:
                    n_loc_err += 1
                    covered_gt_any[best_gt_same] = True
            else:
                n_bkg_err += 1

        n_miss_err += int(np.sum(~covered_gt_any))

    tot_err = max(1, n_cls_err + n_loc_err + n_dup_err + n_bkg_err + n_miss_err)
    return {
        "raw_cls": float(n_cls_err),
        "raw_loc": float(n_loc_err),
        "raw_dup": float(n_dup_err),
        "raw_bkg": float(n_bkg_err),
        "raw_miss": float(n_miss_err),
        "raw_tp": float(n_tp),
        "frac_cls": float(n_cls_err) / tot_err,
        "frac_loc": float(n_loc_err) / tot_err,
        "frac_dup": float(n_dup_err) / tot_err,
        "frac_bkg": float(n_bkg_err) / tot_err,
        "frac_miss": float(n_miss_err) / tot_err,
    }

"""Corrected pinned-native KAIST Reasonable matching and nine-point MR.

Uses DeformCAT's pinned KAISTPedEval. Corrects lost empty-image GT and negative
FPPI indices; positive annotation IDs avoid zero-as-unmatched ambiguity. This
is not a claim of equality with an independently verified official server.
"""
import contextlib
import copy
import importlib
import io
from pathlib import Path
import sys

import numpy as np


def corrected_reasonable_mr(ground_truth,detections,*,native_root,image_ids=None):
    native_root=Path(native_root).resolve()
    if str(native_root) not in sys.path:sys.path.insert(0,str(native_root))
    native=importlib.import_module('evaluation_script.evaluation_script')
    if not Path(native.__file__).resolve().is_relative_to(native_root):raise ValueError('Wrong native MR evaluator imported')
    source=copy.deepcopy(ground_truth);available={int(row['id']) for row in source['images']}
    selected=sorted(available if image_ids is None else image_ids)
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=available:raise ValueError('Unique known MR image IDs required')
    for index,annotation in enumerate(source['annotations'],1):annotation['id']=index
    ordered=[];grouped={image:[] for image in selected}
    for detection in detections:
        if detection['image_id'] not in available:raise ValueError('Unknown MR detection image')
        if detection['image_id'] in grouped:grouped[detection['image_id']].append(copy.deepcopy(detection))
    for image in selected:
        rows=grouped[image]
        rows.sort(key=lambda d:-d['score'])
        ordered.extend(rows[:1000])
    for index,detection in enumerate(ordered,1):
        values=np.asarray([*detection['bbox'],detection['score']],float)
        if detection['category_id']!=1 or not np.isfinite(values).all() or min(values[2:4])<0 or not 0<=values[4]<=1:
            raise ValueError('Invalid canonical MR detection')
        detection.update(id=index,area=values[2]*values[3],iscrowd=0)
    def fail_debugger():raise RuntimeError('Pinned native MR evaluation failed; interactive debugger disabled')
    original_debugger=native.pdb.set_trace
    try:
        native.pdb.set_trace=fail_debugger
        with contextlib.redirect_stdout(io.StringIO()):
            gt=native.KAIST();gt.dataset=source;gt.createIndex()
            dt=native.COCO();dt.dataset=dict(images=copy.deepcopy(source['images']),
                categories=copy.deepcopy(source['categories']),annotations=ordered);dt.createIndex()
            evaluator=native.KAISTPedEval(gt,dt,'bbox','corrected-pinned-native')
            evaluator.params.imgIds=selected;evaluator.params.catIds=[1];evaluator.evaluate(0)
    finally:native.pdb.set_trace=original_debugger
    records=[]
    for image,record in zip(evaluator.params.imgIds,evaluator.evalImgs):
        if record is None:
            truths=sorted(evaluator._gts[image,1],key=lambda g:bool(g['ignore']))
            record=dict(image_id=image,dtScores=[],dtMatches=np.zeros((1,0)),dtIgnore=np.zeros((1,0)),
                        gtIgnore=np.asarray([g['ignore'] for g in truths],bool))
        records.append(record)
    positive=sum(np.count_nonzero(np.asarray(r['gtIgnore'])==0) for r in records)
    ignored=sum(np.count_nonzero(r['gtIgnore']) for r in records)
    references=evaluator.params.fppiThrs
    result=dict(metric='corrected pinned-native Reasonable MR',n_images=len(selected),eligible_gt=int(positive),ignored_gt=int(ignored),
        fppi_reference_points=references.tolist(),iou=.5,height_min=55,occlusions=[0,1],bounds=[5,5,635,507],max_detections=1000,
        annotation_ids_normalized_positive=True,original_ignore_flags_preserved=True,
        qualification='Native matching with empty-image denominator and negative-FPPI-index corrections; MR clamp1e-10; official-server equivalence unverified')
    if not positive:return dict(result,status='UNDEFINED_NO_ELIGIBLE_GT',MR_percent=None,sampled_recall=None)
    scores=np.concatenate([np.asarray(r['dtScores'],float) for r in records])
    matched=np.concatenate([np.asarray(r['dtMatches'])[0]>0 for r in records])
    ignore=np.concatenate([np.asarray(r['dtIgnore'])[0].astype(bool) for r in records])
    order=np.argsort(-scores,kind='stable');matched=matched[order][~ignore[order]]
    tp=np.cumsum(matched);fp=np.cumsum(~matched);fppi=fp/len(selected);recall=tp/positive
    indices=np.searchsorted(fppi,references,side='right')-1
    sampled=np.zeros(len(references));valid=indices>=0;sampled[valid]=recall[indices[valid]]
    miss=np.clip(1-sampled,1e-10,1.)
    return dict(result,status='COMPLETE',MR_percent=float(np.exp(np.log(miss).mean())*100),sampled_recall=sampled.tolist())

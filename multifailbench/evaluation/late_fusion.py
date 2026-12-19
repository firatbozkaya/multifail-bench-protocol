"""Class-aware late NMS, WBF, and availability-aware WBF."""
import numpy as np


def empty():return dict(boxes=np.empty((0,4),np.float32),scores=np.empty(0,np.float32),labels=np.empty(0,np.int64))


def merge(preds,weights,w,h,method):
    from ensemble_boxes import weighted_boxes_fusion
    from multifailbench.evaluation.box_fusion import standard_nms
    active=[(p,v) for p,v in zip(preds,weights) if v>0]
    if not active:return empty()
    if len(active)==1:return active[0][0]
    if method=='nms':
        b,s,l=standard_nms(np.concatenate([p['boxes'] for p,v in active]),np.concatenate([p['scores'] for p,v in active]),np.concatenate([p['labels'] for p,v in active]),iou_thresh=.55)
    else:
        scale=np.array([w,h,w,h])
        b,s,l=weighted_boxes_fusion([np.clip(p['boxes']/scale,0,1).tolist() for p,v in active],
            [p['scores'].tolist() for p,v in active],[p['labels'].tolist() for p,v in active],
            weights=[v for p,v in active],iou_thr=.55,skip_box_thr=0)
        b=b*scale
    return dict(boxes=np.asarray(b,np.float32).reshape(-1,4),scores=np.asarray(s,np.float32),labels=np.asarray(l,np.int64))

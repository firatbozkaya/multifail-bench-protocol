"""Common prediction and physical-condition contracts across isolated runtimes."""
import numpy as np
import contextlib
import io
import math
import sys
import time


def allocation_deadline(start,node_hours,job_hours,now=None):
    now=time.time() if now is None else now
    if not all(math.isfinite(v) for v in [start,node_hours,job_hours,now]) or start>now+1 or min(node_hours,job_hours)<=0:
        raise ValueError('Finite real allocation start and positive whole-node budget required')
    return start+min(node_hours,job_hours)*3600-120


def guarded_native_nms(function,*args,**kwargs):
    messages=io.StringIO()
    with contextlib.redirect_stdout(messages):result=function(*args,**kwargs)
    message=messages.getvalue()
    if 'NMS time limit' in message:raise RuntimeError(message.strip())
    if message:print(message,end='',file=sys.stderr)
    return result


def validate_training_identity(receipt,model):
    if receipt.get('status')!='COMPLETE' or receipt.get('outputs',{}).get('best.pt')!=model['sha256']:
        raise ValueError('Checkpoint is not the bound full-training output')
    for field,expected in [('task_fingerprint',model['training_fingerprint']),
                           *[(k,model[k]) for k in ['support_sha256','dataset','method','seed','modality']]]:
        if receipt.get(field)!=expected:raise ValueError('Training/model identity mismatch: '+field)


def physical_conditions(conditions,replicates):
    if not replicates or len(set(replicates))!=len(replicates) or any(type(r) is not int or r<0 for r in replicates):
        raise ValueError('Unique nonnegative corruption replicates required')
    if len(set(conditions))!=len(conditions) or ('CLEAN',0) not in conditions:
        raise ValueError('Unique conditions including clean required')
    return [(code,severity,replicate) for code,severity in conditions
            for replicate in ([0] if code=='CLEAN' else replicates)]


def restore_prediction(record):
    return dict(boxes=np.asarray(record['boxes'],dtype=np.float32).reshape(-1,4),
                scores=np.asarray(record['scores'],dtype=np.float32),
                labels=np.asarray(record['labels']))


def validate_prediction(record,classes):
    boxes=np.asarray(record['boxes']);scores=np.asarray(record['scores']);labels=np.asarray(record['labels'])
    if boxes.shape!=(len(labels),4) or labels.ndim!=1 or scores.shape!=(len(labels),):
        raise ValueError('Prediction shape mismatch')
    if not all(np.isfinite(v).all() for v in [boxes,scores,labels]):raise ValueError('Nonfinite prediction')
    if np.any(scores<0) or np.any(scores>1):raise ValueError('Confidence outside unit interval')
    if np.any(labels!=labels.astype(np.int64)) or np.any(labels<0) or np.any(labels>=classes):
        raise ValueError('Prediction label outside canonical classes')
    if np.any(boxes[:,2:]<boxes[:,:2]):raise ValueError('Reversed prediction box')
    return record

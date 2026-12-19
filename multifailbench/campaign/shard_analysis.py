"""Reference COCO points and crossed bootstrap contributions for one closed shard."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.inference import restore_prediction,validate_prediction
from multifailbench.campaign.tasks import digest
from multifailbench.evaluation.metrics import compute_ap_per_class,prepare_ap50_resampling
from multifailbench.evaluation.provenance import json_safe


def write_json(path,value):
    partial=path.with_suffix('.partial.json');partial.write_text(json.dumps(json_safe(value),indent=2,allow_nan=False)+'\n');partial.replace(path)


def analyze_shard(task):
    path=Path(task['predictions']);receipt=json.loads(Path(task['receipt']).read_text())
    if receipt['status']!='COMPLETE' or receipt['fingerprint']!=task['fingerprint'] or receipt['image_ids']!=task['image_ids']:
        raise ValueError('Prediction shard identity mismatch')
    if digest(path)!=receipt['sha256'] or digest(task['draws'])!=task['draws_sha256']:raise ValueError('Prediction/resampling bytes changed')
    scientific={k:task[k] for k in ['fingerprint','draws_sha256','image_ids','split','code','severity','replicate','classes','models','analysis_source_sha256']}
    seeds=task.get('training_seeds',[42,43,44])
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Unique training runs or one fixed checkpoint required')
    scientific['training_seeds']=seeds
    scientific['predictions_sha256']=receipt['sha256']
    fingerprint=hashlib.sha256(json.dumps(scientific,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    out=Path(task['out']);out.mkdir(parents=True,exist_ok=True)
    name=f"{task['split']}-{task['code']}-{task['severity']}-r{task['replicate']}"
    seal=out/(name+'.analysis.json');arrays_path=out/(name+'.bootstrap.npz');points_path=out/(name+'.metrics.json')
    result=dict(arrays=str(arrays_path),points=str(points_path),seal=str(seal))
    if seal.exists():
        old=json.loads(seal.read_text())
        if old['fingerprint']!=fingerprint or old['status']!='COMPLETE':raise ValueError('Analysis resume identity changed')
        for filename,sha in old['outputs'].items():
            if digest(out/filename)!=sha:raise ValueError('Closed analysis output changed')
        return result
    with gzip.open(path,'rt') as stream:rows=[json.loads(line) for line in stream]
    if [r['image_id'] for r in rows]!=task['image_ids']:raise ValueError('Prediction shard support/order mismatch')
    names=task['models'];expected={m if s is None else f'{m}::s{s}' for m in names for s in seeds}
    if any(set(r['predictions'])!=expected for r in rows):raise ValueError('Incomplete model/seed prediction grid')
    gt=[dict(boxes=np.asarray(r['gt']['boxes'],dtype=np.float32).reshape(-1,4),labels=np.asarray(r['gt']['labels'])) for r in rows]
    presence=np.zeros((len(rows),task['classes']),bool)
    for index,truth in enumerate(gt):
        labels=truth['labels']
        if np.any(labels!=labels.astype(int)) or np.any(labels<0) or np.any(labels>=task['classes']):raise ValueError('Invalid canonical GT class')
        presence[index,labels.astype(int)]=True
    with np.load(task['draws'],allow_pickle=False) as archive:
        training=archive['training'];corruption=archive['corruption'];n_boot=len(training)
        key='validation' if task['split']=='val' else 'test'
        offsets=archive[key+'_offsets'];flat=archive[key+'_indices']
        indices=[flat[offsets[i]:offsets[i+1]] for i in range(n_boot)]
    if training.shape!=(n_boot,len(seeds)) or corruption.shape!=(n_boot,3) or np.any(training<0) or np.any(training>=len(seeds)) or np.any(corruption<0) or np.any(corruption>2):
        raise ValueError('Declared training-run and three corruption draws required')
    if not presence.any(axis=0).all() or any(not presence[index].any(axis=0).all() for index in indices):
        raise ValueError('Absent GT class changes the bootstrap macro denominator')
    eligible=np.ones(n_boot,bool) if task['code']=='CLEAN' else (corruption==task['replicate']).any(axis=1)
    bootstrap=np.zeros((n_boot,len(names)));point=np.zeros(len(names));metrics=[]
    for model_index,model in enumerate(names):
        for seed_index,seed in enumerate(seeds):
            full_name=model if seed is None else f'{model}::s{seed}'
            predictions=[restore_prediction(r['predictions'][full_name]) for r in rows]
            for prediction in predictions:validate_prediction(prediction,task['classes'])
            scores=compute_ap_per_class(predictions,gt,task['classes'],include_zero_area_predictions=True)
            scores['zero_area_detections']=sum(int(((p['boxes'][:,2]==p['boxes'][:,0]) | (p['boxes'][:,3]==p['boxes'][:,1])).sum()) for p in predictions)
            scores['AP50_positive_box_sensitivity']=compute_ap_per_class(predictions,gt,task['classes'],ap50_only=True)['mAP_50']
            scores['prediction_policy']='Strict COCO includes zero-area proposals as false positives; positive-box-only AP50 is a sensitivity check'
            if not np.isfinite(scores['mAP_50']):raise ValueError('Undefined reference AP50')
            evaluate=prepare_ap50_resampling(predictions,gt,task['classes'],include_zero_area_predictions=True)
            if abs(evaluate(np.arange(len(rows)))-scores['mAP_50'])>1e-10:raise ValueError('Cached AP50 does not reproduce reference COCO')
            point[model_index]+=scores['mAP_50']/len(seeds)
            weights=(training==seed_index).mean(axis=1)
            for draw in np.flatnonzero(eligible & (weights>0)):
                value=evaluate(indices[draw])
                if not np.isfinite(value):raise ValueError('Undefined pooled bootstrap AP50')
                bootstrap[draw,model_index]+=weights[draw]*value
            metrics.append(dict(model=model,training_seed=seed,split=task['split'],code=task['code'],
                severity=task['severity'],corruption_replicate=task['replicate'],metrics=scores))
    partial=arrays_path.with_suffix('.partial.npz')
    np.savez_compressed(partial,point=point,bootstrap=bootstrap,eligible_corruption_draw=eligible)
    partial.replace(arrays_path);write_json(points_path,metrics)
    write_json(seal,dict(status='COMPLETE',fingerprint=fingerprint,scientific_identity=scientific,n_boot=n_boot,
        conditioning='fixed checkpoint; no training variance estimated' if seeds==[None] else 'crossed training-run resampling',
        outputs={p.name:digest(p) for p in [arrays_path,points_path]},
        bootstrap='Pooled per-model/train/realization COCO AP, averaged over sampled training runs; unsampled corruption rows are masked, never reported as zero AP'))
    return result

"""Fixed-checkpoint external full-suite AP uncertainty and separate KAIST MR."""
import argparse
from concurrent.futures import as_completed
import csv
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np

from multifailbench.campaign.inference import allocation_deadline,physical_conditions
from multifailbench.campaign.process_pool import terminating_process_pool
from multifailbench.campaign.shard_analysis import analyze_shard,write_json
from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import combine_realizations,profile_weights
from multifailbench.corruptions.engine import MultiFailCorruptionEngine

SOURCE_ROOT=Path(__file__).resolve().parents[1]


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inference',type=Path,required=True)
    ap.add_argument('--resampling',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--allocation-start-epoch',type=float,required=True);ap.add_argument('--node-hours-left',type=float,required=True)
    ap.add_argument('--job-hours',type=float,required=True);ap.add_argument('--workers',type=int,default=32);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();deadline=allocation_deadline(args.allocation_start_epoch,args.node_hours_left,args.job_hours)
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=args.resume)
    path=args.inference/'manifest.json';run=json.loads(path.read_text());config=run['identity']['config'];dataset=config['dataset']
    if run['status']!='COMPLETE' or run['identity']['probe'] or dataset not in ['KAIST','LLVIP']:
        raise ValueError('Complete admitted fixed-checkpoint external inference required')
    support=json.loads(Path(config['support']).read_text());plan=json.loads((args.resampling/'manifest.json').read_text())
    draws=args.resampling/'draws.npz';models=sorted(config['expected_models'])
    if plan['status']!='FROZEN_FIXED_CHECKPOINT_DRAWS' or plan['n_boot']!=1000 or plan['dataset']!=dataset or plan['models']!=models:
        raise ValueError('Frozen external model/resampling identity mismatch')
    if digest(config['support'])!=config['support_sha256'] or plan['support_sha256']!=config['support_sha256'] or digest(draws)!=plan['draws_sha256']:
        raise ValueError('External support/resampling bytes changed')
    ids=support['splits']['test']
    if len(ids)!={'KAIST':2252,'LLVIP':3463}[dataset] or len(models)!={'KAIST':6,'LLVIP':2}[dataset]:raise ValueError('Wrong complete external cohort or model pool')
    conditions=MultiFailCorruptionEngine().list_all_conditions()
    if [tuple(v) for v in plan['conditions']]!=conditions:raise ValueError('External condition inventory changed')
    if digest(SOURCE_ROOT/'multifailbench/corruptions/engine.py')!=run['identity']['source']['multifailbench/corruptions/engine.py']:
        raise ValueError('Measured corruption implementation differs')
    physical=physical_conditions(conditions,[0,1,2]);names={f'test-{c}-{s}-r{r}' for c,s,r in physical}
    if len(run['completed'])!=349 or set(run['completed'])!=names:raise ValueError('Incomplete external prediction grid')
    sources=[Path(__file__),SOURCE_ROOT/'multifailbench/campaign/shard_analysis.py',SOURCE_ROOT/'multifailbench/campaign/kaist_mr.py',
             SOURCE_ROOT/'multifailbench/campaign/uncertainty.py',SOURCE_ROOT/'multifailbench/campaign/process_pool.py',
             SOURCE_ROOT/'multifailbench/evaluation/metrics.py',SOURCE_ROOT/'multifailbench/campaign/tasks.py']
    source={str(p.relative_to(SOURCE_ROOT)):digest(p) for p in sources}
    source_sha=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    identity=dict(inference_manifest_sha256=digest(path),draws_sha256=plan['draws_sha256'],source=source,
        evaluation_version='1.2.1-strict-zero-proposal-coco',
        dependencies={n:importlib.metadata.version(n) for n in ['numpy','scipy','pycocotools']})
    status=args.out/'manifest.json'
    if status.exists() and json.loads(status.read_text())['identity']!=identity:raise ValueError('External analysis resume identity changed')
    state=dict(status='RUNNING',dataset=dataset,identity=identity,completed=[]);write_json(status,state)
    tasks=[]
    for code,severity,replicate in physical:
        name=f'test-{code}-{severity}-r{replicate}'
        tasks.append(dict(predictions=str(args.inference/(name+'.jsonl.gz')),receipt=str(args.inference/(name+'.receipt.json')),
            out=str(args.out/'shards'),fingerprint=run['fingerprint'],draws=str(draws),draws_sha256=plan['draws_sha256'],
            image_ids=ids,split='test',code=code,severity=severity,replicate=replicate,classes=1,models=models,
            training_seeds=[None],analysis_source_sha256=source_sha))
    try:
        with terminating_process_pool(max_workers=args.workers) as pool:
            pending={pool.submit(analyze_shard,t):t for t in tasks}
            for future in as_completed(pending,timeout=max(0,deadline-time.time())):
                task=pending[future];future.result();state['completed'].append(f"{task['code']}-{task['severity']}-r{task['replicate']}")
                write_json(status,state);print('FIXED_EXTERNAL_SHARD_COMPLETE',dataset,state['completed'][-1],len(state['completed']),flush=True)
                if time.time()>=deadline:raise TimeoutError('External analysis lease ended')
        summarize(args,plan,models,conditions,tasks,state,deadline)
        if dataset=='KAIST':mr_context(args,config,ids,models,state,deadline)
        state.update(status='COMPLETE',conditioning=plan['conditioning'],n_boot=1000,n_images=len(ids),n_groups=plan['n_groups'],
                     caveat=plan['caveat'],outputs={p.name:digest(p) for p in args.out.iterdir() if p.is_file() and p.name!='manifest.json'})
    except BaseException as error:
        state.update(status='INTERRUPTED' if isinstance(error,(TimeoutError,KeyboardInterrupt)) else 'FAILED',error=repr(error));raise
    finally:write_json(status,state)
    print('FIXED_CHECKPOINT_EXTERNAL_ANALYSIS_COMPLETE',dataset,flush=True)


def summarize(args,plan,models,conditions,tasks,state,deadline):
    with np.load(args.resampling/'draws.npz',allow_pickle=False) as archive:corruption=archive['corruption']
    measured={};raw_metrics={};complete_metrics=[]
    for task in tasks:
        if time.time()>=deadline:raise TimeoutError('External aggregation lease ended')
        name=f"test-{task['code']}-{task['severity']}-r{task['replicate']}"
        with np.load(args.out/'shards'/(name+'.bootstrap.npz'),allow_pickle=False) as arrays:
            measured[task['code'],task['severity'],task['replicate']]={k:arrays[k] for k in ['point','bootstrap']}
        rows=json.loads((args.out/'shards'/(name+'.metrics.json')).read_text());complete_metrics.extend(rows)
        for row in rows:raw_metrics.setdefault((row['code'],row['severity'],row['model']),[]).append(row['metrics'])
    scores=[]
    for code,severity in conditions:
        reps={r:measured[code,severity,r] for r in ([0] if code=='CLEAN' else [0,1,2])}
        point,boot=combine_realizations(reps,corruption,clean=code=='CLEAN');scores.append(np.vstack([point,boot]))
    values=np.stack(scores,axis=-1)
    if values.shape!=(1001,len(models),117) or not np.isfinite(values).all():raise ValueError('Incomplete conditional external score array')
    macro=values@profile_weights(conditions,'all');summary=[];rows=[]
    clean=conditions.index(('CLEAN',0))
    def average(records,key):
        numbers=[r[key] for r in records]
        return float(np.mean(numbers)) if all(n is not None and np.isfinite(n) for n in numbers) else None
    for index,model in enumerate(models):
        low,high=np.quantile(macro[1:,index],[.025,.975]);clean_low,clean_high=np.quantile(values[1:,index,clean],[.025,.975])
        summary.append(dict(model=model,n_test_images=plan['n_images'],n_groups=plan['n_groups'],clean_AP50=values[0,index,clean],
            clean_low=clean_low,clean_high=clean_high,profile_macro_AP50=macro[0,index],macro_low=low,macro_high=high,
            conditioning='fixed weights; image groups and corruption only; no training variance',range_type='exploratory pointwise bootstrap'))
        for position,(code,severity) in enumerate(conditions):
            lo,hi=np.quantile(values[1:,index,position],[.025,.975]);metrics=raw_metrics[code,severity,model]
            row=dict(model=model,code=code,severity=severity,AP50=values[0,index,position],AP50_low=lo,AP50_high=hi)
            row.update({k:average(metrics,k) for k in ['mAP_50_95','overall_fnr','ECE','AP_S_50_95','AP_M_50_95','AP_L_50_95']});rows.append(row)
            row['mean_zero_area_detections']=average(metrics,'zero_area_detections')
            row['AP50_positive_box_only']=average(metrics,'AP50_positive_box_sensitivity')
            row['strict_minus_positive_box_AP50']=row['AP50']-row['AP50_positive_box_only']
    write_csv(args.out/'model_summary.csv',summary);write_csv(args.out/'condition_results.csv',rows)
    write_json(args.out/'all_realization_metrics.json',complete_metrics)
    np.savez_compressed(args.out/'conditional_arrays.npz',values=values,models=np.asarray(models),conditions=np.asarray([f'{c}:{s}' for c,s in conditions]))


def mr_context(args,config,ids,models,state,deadline):
    from multifailbench.campaign.kaist_mr import corrected_reasonable_mr
    native=Path(next(w['external_root'] for w in config['workers'] if w['method']=='deformcat'))/'DeformCAT'
    gt_path=native/'evaluation_script/KAIST_annotation.json';expected='07f525a4a28ebf96b026c367d9222115896671f9512a29b441307efa4d9a525d'
    if digest(gt_path)!=expected:raise ValueError('Pinned improved KAIST MR targets changed')
    checks={v['path']:v['sha256'] for v in config['source_checks']}
    for name in ['evaluation_script.py','coco.py','cocoeval.py']:
        path=native/'evaluation_script'/name
        if digest(path)!=checks[str(path)]:raise ValueError('Pinned KAIST native matching source changed')
    truth=json.loads(gt_path.read_text());mapping={r['im_name'].replace('/','_'):int(r['id']) for r in truth['images']}
    if set(mapping)!=set(ids) or len(mapping)!=2252:raise ValueError('Canonical/Reasonable KAIST image mapping differs')
    with gzip.open(args.inference/'test-CLEAN-0-r0.jsonl.gz','rt') as stream:records=[json.loads(line) for line in stream]
    output=[];detail=[]
    for model in models:
        detections=[]
        for record in records:
            prediction=record['predictions'][model]
            for box,score,label in zip(prediction['boxes'],prediction['scores'],prediction['labels']):
                if label!=0:raise ValueError('KAIST MR class mapping differs')
                x1,y1,x2,y2=box
                if x2<x1 or y2<y1:raise ValueError('Reversed saved KAIST box')
                detections.append(dict(image_id=mapping[record['image_id']],category_id=1,bbox=[x1,y1,x2-x1,y2-y1],score=score))
        for name,image_ids,positives in [('all',range(2252),1455),('day',range(1455),989),('night',range(1455,2252),466)]:
            if time.time()>=deadline:raise TimeoutError('Separate KAIST MR lease ended')
            result=corrected_reasonable_mr(truth,detections,native_root=native,image_ids=list(image_ids))
            if result['eligible_gt']!=positives:raise ValueError('KAIST Reasonable eligible GT count changed')
            output.append(dict(model=model,subset=name,MR_percent=result['MR_percent'],n_images=result['n_images'],eligible_gt=result['eligible_gt'],
                metric='corrected pinned-native Reasonable MR; CLEAN only; official server equality unverified'))
            detail.append(dict(model=model,subset=name,result=result))
    write_csv(args.out/'kaist_clean_reasonable_MR.csv',output)
    write_json(args.out/'kaist_mr_protocol.json',dict(annotation_sha256=expected,source={p.name:digest(p) for p in [native/'evaluation_script'/n for n in ['evaluation_script.py','coco.py','cocoeval.py']]},
        annotation_info=truth['info_improved'],coordinate_policy='CanonicalXYXY toXYWH; zero-based image IDs, category1; no coordinate shift',
        scope='CLEAN fixed-checkpoint context, separate ground truth/protocol from full117-condition COCO AP',results=detail))


if __name__=='__main__':main()

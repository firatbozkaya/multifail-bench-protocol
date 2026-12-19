"""Complete13-model/117-condition analysis with frozen crossed resampling."""
import argparse
from concurrent.futures import as_completed
import csv
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from multifailbench.campaign.inference import allocation_deadline,physical_conditions
from multifailbench.campaign.shard_analysis import analyze_shard,write_json
from multifailbench.campaign.process_pool import terminating_process_pool
from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import (canonical_models,validate_analysis_inventory,
    combine_realizations,profile_weights,primary_statistics,max_standardized_ranges)
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from multifailbench.evaluation.provenance import json_safe
SOURCE_ROOT=Path(__file__).resolve().parents[1]


def write_csv(path,rows):
    if not rows:raise ValueError('Cannot publish an empty analysis table')
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inference',type=Path,required=True)
    ap.add_argument('--resampling',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=64);ap.add_argument('--allocation-start-epoch',type=float,required=True)
    ap.add_argument('--node-hours-left',type=float,required=True);ap.add_argument('--job-hours',type=float,default=7.9)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    deadline=allocation_deadline(args.allocation_start_epoch,args.node_hours_left,args.job_hours)
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=args.resume)
    manifest_path=args.inference/'manifest.json';manifest=json.loads(manifest_path.read_text());identity=manifest['identity']
    if manifest['status']!='COMPLETE' or identity['probe'] or identity['config']['dataset']!='M3FD':
        raise ValueError('Complete controlled M3FD inference required')
    support_path=Path(identity['config']['support']);support=json.loads(support_path.read_text())
    if digest(support_path)!=identity['config']['support_sha256']:raise ValueError('Inference support changed')
    if support['counts']!={'train':2940,'val':420,'test':840}:raise ValueError('Wrong controlled cohort')
    plan=json.loads((args.resampling/'manifest.json').read_text());draw_path=args.resampling/'draws.npz'
    if plan['status']!='FROZEN_RESAMPLING_DRAWS' or plan['n_boot']!=1000 or plan['support_sha256']!=digest(support_path) or digest(draw_path)!=plan['draws_sha256']:
        raise ValueError('Frozen1000-draw support identity mismatch')
    conditions=MultiFailCorruptionEngine().list_all_conditions();models=canonical_models()
    validate_analysis_inventory(models,[tuple(v) for v in plan['conditions']])
    if set(plan['models'])!=set(models):raise ValueError('Frozen candidate inventory changed')
    expected_models={f'{m}::s{s}' for m in models for s in [42,43,44]}
    if set(identity['config']['expected_models'])!=expected_models:raise ValueError('Incomplete trained model/seed inventory')
    if digest(SOURCE_ROOT/'multifailbench/corruptions/engine.py')!=identity['source']['multifailbench/corruptions/engine.py']:
        raise ValueError('Corruption source differs from measured inference')
    physical=physical_conditions(conditions,[0,1,2])
    expected_names={f'{split}-{c}-{s}-r{r}' for split in ['val','test'] for c,s,r in physical}
    if set(manifest['completed'])!=expected_names or len(manifest['completed'])!=698:
        raise ValueError('Incomplete physical prediction grid')
    sources=[Path(__file__),Path('multifailbench/campaign/shard_analysis.py'),Path('multifailbench/campaign/uncertainty.py'),
             Path('multifailbench/campaign/inference.py'),Path('multifailbench/evaluation/metrics.py')]
    sources += [Path('multifailbench/campaign/process_pool.py'),Path('multifailbench/campaign/tasks.py'),
                Path('multifailbench/evaluation/provenance.py')]
    sources=[p if p.is_absolute() else SOURCE_ROOT/p for p in sources]
    source={str(p.relative_to(SOURCE_ROOT)):digest(p) for p in sources}
    source_sha=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    analysis_identity=dict(inference_manifest_sha256=digest(manifest_path),resampling_sha256=plan['draws_sha256'],
        source=source,evaluation_version='1.2.1-strict-zero-proposal-coco',
        dependencies={n:importlib.metadata.version(n) for n in ['numpy','scipy','pycocotools']})
    status_path=args.out/'manifest.json'
    if status_path.exists() and json.loads(status_path.read_text())['identity']!=analysis_identity:
        raise ValueError('Analysis resume identity changed')
    state=dict(status='RUNNING',identity=analysis_identity,completed=[]);write_json(status_path,state)
    tasks=[]
    for split in ['val','test']:
        for code,severity,replicate in physical:
            name=f'{split}-{code}-{severity}-r{replicate}'
            tasks.append(dict(predictions=str(args.inference/(name+'.jsonl.gz')),
                receipt=str(args.inference/(name+'.receipt.json')),out=str(args.out/'shards'),fingerprint=manifest['fingerprint'],
                draws=str(draw_path),draws_sha256=plan['draws_sha256'],image_ids=support['splits'][split],split=split,
                code=code,severity=severity,replicate=replicate,classes=6,models=models,analysis_source_sha256=source_sha))
    if args.workers<1:raise ValueError('Positive CPU worker count required')
    try:
        calculate_shards(tasks,args,state,status_path,deadline)
        finish(args,plan,models,conditions,tasks,state,deadline)
    except BaseException as error:
        state.update(status='INTERRUPTED' if isinstance(error,(TimeoutError,KeyboardInterrupt)) else 'FAILED',error=repr(error))
        write_json(status_path,state);raise
    state['status']='COMPLETE';write_json(status_path,state)
    print('CONTROLLED_CROSSED_ANALYSIS_COMPLETE',flush=True)


def calculate_shards(tasks,args,state,status_path,deadline):
    with terminating_process_pool(max_workers=args.workers) as pool:
        pending={pool.submit(analyze_shard,task):task for task in tasks}
        for future in as_completed(pending,timeout=max(0,deadline-time.time())):
            task=pending[future];future.result()
            state['completed'].append(f"{task['split']}-{task['code']}-{task['severity']}-r{task['replicate']}")
            write_json(status_path,state)
            print('REFERENCE_BOOTSTRAP_SHARD_COMPLETE',state['completed'][-1],len(state['completed']),flush=True)
            if time.time()>=deadline:raise TimeoutError('Whole-node analysis lease ended')


def finish(args,plan,models,conditions,tasks,state,deadline):
    if time.time()>=deadline:raise TimeoutError('Whole-node analysis lease ended')
    with np.load(args.resampling/'draws.npz',allow_pickle=False) as archive:corruption=archive['corruption']
    measured={};metric_rows={};all_metrics=[]
    for task in tasks:
        if time.time()>=deadline:raise TimeoutError('Analysis aggregation lease ended')
        name=f"{task['split']}-{task['code']}-{task['severity']}-r{task['replicate']}"
        with np.load(args.out/'shards'/(name+'.bootstrap.npz'),allow_pickle=False) as arrays:
            measured[(task['split'],task['code'],task['severity'],task['replicate'])]={k:arrays[k] for k in ['point','bootstrap']}
        rows=json.loads((args.out/'shards'/(name+'.metrics.json')).read_text());all_metrics.extend(rows)
        for row in rows:metric_rows.setdefault((row['split'],row['code'],row['severity'],row['model']),[]).append(row['metrics'])
    values={}
    for split in ['val','test']:
        scores=[]
        for code,severity in conditions:
            reps={r:measured[(split,code,severity,r)] for r in ([0] if code=='CLEAN' else [0,1,2])}
            point,boot=combine_realizations(reps,corruption,clean=code=='CLEAN')
            scores.append(np.vstack([point,boot]))
        values[split]=np.stack(scores,axis=-1)
    if any(v.shape!=(1001,13,117) or not np.isfinite(v).all() for v in values.values()):raise ValueError('Incomplete crossed score tensor')
    primary=[]
    for i in range(1001):
        if time.time()>=deadline:raise TimeoutError('Primary analysis lease ended')
        primary.append(primary_statistics(values['test'][i],values['val'][i],models,conditions))
    contrasts=np.stack([v['contrasts'] for v in primary]);ranges=max_standardized_ranges(contrasts[0],contrasts[1:])
    primary_rows=[]
    for i,name in enumerate(plan['primary_contrasts']):
        primary_rows.append(dict(contrast=name,estimate=contrasts[0,i],simultaneous_low=ranges['low'][i],
            simultaneous_high=ranges['high'][i],bootstrap_standard_error=ranges['standard_error'][i],
            critical_max_standardized=ranges['critical'],n_boot=1000,training_runs=3,
            method='approximate max-standardized bootstrap; three fixed primary contrasts'))
    write_csv(args.out/'primary_contrasts.csv',primary_rows)
    write_json(args.out/'primary_uncertainty.json',dict(point=primary[0],ranges=ranges,
        qualifications=plan['caveat'],validation_reselection=True,training_data_and_selected_epochs_conditioned_on=True,
        zero_empirical_variance=ranges['zero_empirical_variance']))
    from collections import Counter
    write_json(args.out/'validation_selector_frequencies.json',dict(
        clean=Counter(v['clean_selected'] for v in primary[1:]),full40=Counter(v['full_selected'] for v in primary[1:]),
        paired=Counter(v['clean_selected']+' -> '+v['full_selected'] for v in primary[1:])))
    clean_index=conditions.index(('CLEAN',0));weights=profile_weights(conditions,'all')
    macro=values['test']@weights;clean=values['test'][:,:,clean_index]
    summary=[];condition_rows=[];class_rows=[]
    metric_keys=['mAP_50_95','overall_fnr','ECE','AP_S_50_95','AP_M_50_95','AP_L_50_95']
    def mean_defined(records,key):
        v=[r[key] for r in records]
        return float(np.mean(v)) if all(x is not None and np.isfinite(x) for x in v) else None
    profile_codes=sorted({c for c,s in conditions if c!='CLEAN'})
    profile_values=np.stack([values['test'][:,:,[i for i,(c,s) in enumerate(conditions) if c==code]].mean(axis=2)
                             for code in profile_codes],axis=-1)
    objective_worst=np.argsort(profile_values.max(axis=1),axis=1,kind='stable')[:,:4]
    objective_tail=np.stack([profile_values[i][:,objective_worst[i]].mean(axis=1) for i in range(1001)])
    write_json(args.out/'objective_tail_profiles.json',dict(point_profiles=[profile_codes[i] for i in objective_worst[0]],
        criterion='Four smallest profile-wise best-candidate AP50 values; exploratory, recomputed inside every bootstrap draw',
        profiles=profile_codes))
    for model_index,model in enumerate(models):
        if time.time()>=deadline:raise TimeoutError('Summary analysis lease ended')
        interval=np.quantile(macro[1:,model_index],[.025,.975]);clean_interval=np.quantile(clean[1:,model_index],[.025,.975])
        tail_interval=np.quantile(objective_tail[1:,model_index],[.025,.975])
        summary.append(dict(model=model,n_test_images=840,n_training_seeds=3,n_corruption_realizations=3,
            clean_AP50=clean[0,model_index],clean_low=clean_interval[0],clean_high=clean_interval[1],
            profile_macro_AP50=macro[0,model_index],macro_low=interval[0],macro_high=interval[1],
            objective_four_profile_tail=objective_tail[0,model_index],tail_low=tail_interval[0],tail_high=tail_interval[1],
            worst_condition_AP50=min(values['test'][0,model_index,i] for i,(c,s) in enumerate(conditions) if c!='CLEAN'),
            range_type='exploratory pointwise crossed bootstrap; not simultaneous'))
        for condition_index,(code,severity) in enumerate(conditions):
            metrics=metric_rows[('test',code,severity,model)]
            lo,hi=np.quantile(values['test'][1:,model_index,condition_index],[.025,.975])
            row=dict(model=model,code=code,severity=severity,AP50=values['test'][0,model_index,condition_index],
                     AP50_low=lo,AP50_high=hi,n_test_images=840,physical_measurements=len(metrics))
            row.update({k:mean_defined(metrics,k) for k in metric_keys});row['ECE_defined_runs']=sum(v['ECE'] is not None for v in metrics)
            row['mean_zero_area_detections']=mean_defined(metrics,'zero_area_detections')
            row['AP50_positive_box_only']=mean_defined(metrics,'AP50_positive_box_sensitivity')
            row['strict_minus_positive_box_AP50']=row['AP50']-row['AP50_positive_box_only']
            condition_rows.append(row)
            for category in range(6):
                numbers=[r['ap50_per_class'].get(str(category)) for r in metrics]
                if any(v is None for v in numbers):raise ValueError('Missing canonical class AP')
                class_rows.append(dict(model=model,code=code,severity=severity,category=category,AP50=float(np.mean(numbers))))
    write_csv(args.out/'model_summary.csv',summary);write_csv(args.out/'condition_results.csv',condition_rows)
    write_csv(args.out/'class_condition_results.csv',class_rows)
    write_json(args.out/'all_seed_realization_metrics.json',all_metrics)
    # Appearance-only sensitivity is an explicit different11-candidate pool.
    keep=[i for i,m in enumerate(models) if not m.endswith('::late_wbf_valid')]
    appearance=primary_statistics(values['test'][0,keep],values['val'][0,keep],[models[i] for i in keep],conditions)
    write_json(args.out/'appearance_only_sensitivity.json',dict(status='EXPLORATORY_POINT_ESTIMATE',pool=[models[i] for i in keep],result=appearance))
    from scipy.stats import kendalltau,spearmanr
    tau=kendalltau(clean[0],macro[0]);rho=spearmanr(clean[0],macro[0])
    write_json(args.out/'ranking_stability.json',dict(kendall_tau=float(tau.statistic),spearman_rho=float(rho.statistic),
        scope='Descriptive ranking of13 fixed candidate configurations; no independent-model hypothesis test'))
    np.savez_compressed(args.out/'hierarchical_arrays.npz',validation=values['val'],test=values['test'],
        models=np.asarray(models),conditions=np.asarray([f'{c}:{s}' for c,s in conditions]),contrasts=contrasts)
    state.update(n_boot=1000,models=models,n_test_images=840,n_validation_images=420,n_training_runs_per_configuration=3,
        source_shards=698,physical_clean_reuse=True,qualifications=plan['caveat'],
        outputs={p.name:digest(p) for p in args.out.iterdir() if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()

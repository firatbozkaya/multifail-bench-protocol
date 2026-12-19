"""Exploratory composition, selection, objective and interaction diagnostics.

Consumes only closed controlled results. All ranges below are pointwise and
reuse the frozen crossed draws; none extends the three-primary-contrast family.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.diagnostics import load_closed_main,selection_draws,interaction_draws
from multifailbench.campaign.shard_analysis import write_json
from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import profile_weights
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from scripts.analyze_objective_sensitivity import lower_tail,mixture_scores,mixture_envelope

SOURCE_ROOT=Path(__file__).resolve().parents[1]


def write_csv(path,rows):
    if not rows:raise ValueError('An empty table cannot represent completed diagnostics')
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def interval(values):
    values=np.asarray(values)
    return dict(estimate=float(values[0]),low=float(np.quantile(values[1:],.025)),
                high=float(np.quantile(values[1:],.975)))


def derive(data,out):
    models=data['models'];conditions=data['conditions'];test=data['test'];validation=data['validation']
    engine=MultiFailCorruptionEngine();codes=sorted(engine.profiles)
    profiles=np.stack([test[:,:,[i for i,(c,s) in enumerate(conditions) if c==code]].mean(axis=2) for code in codes],axis=-1)
    appearance=[i for i,m in enumerate(models) if not m.endswith('::late_wbf_valid')]
    selectors=[];frequencies=[];selector_draws={}
    for pool_name,pool in [('all13',list(range(13))),('appearance11',appearance)]:
        for protocol in ['clean','base8','base','all']:
            selected,regret=selection_draws(validation,test,models,conditions,protocol,pool)
            selectors.append(dict(pool=pool_name,protocol=protocol,selected=selected[0],**interval(regret)))
            frequencies.append(dict(pool=pool_name,protocol=protocol,counts=dict(Counter(selected[1:]))))
            selector_draws[pool_name+'_'+protocol]=regret
    write_csv(out/'validation_selection.csv',selectors);write_json(out/'selection_frequencies.json',frequencies)
    np.savez_compressed(out/'selection_regret_draws.npz',**selector_draws)
    kept=[i for i,c in enumerate(codes) if c not in {'S01','S02','M12','M13'}]
    pairs=[(models.index(f+'::rgb'),models.index(f+'::'+rule)) for f in ['yolo11n','yolo26n']
           for rule in ['late_nms','late_wbf','late_wbf_valid']]
    composition=[]
    for rgb,fused in pairs:
        difference=profiles[:,fused]-profiles[:,rgb]
        loo=(difference[0].sum()-difference[0])/39
        composition.append(dict(model=models[fused],reference=models[rgb],retained_profiles=36,
            full40_difference=float(difference[0].mean()),**interval(difference[:,kept].mean(axis=1)),
            leave_one_out_min=float(loo.min()),leave_one_out_max=float(loo.max())))
    write_csv(out/'complete_loss_exclusion.csv',composition)
    tail_rows=[];membership=[];tail_draws={}
    for suite,indices in [('full40',list(range(40))),('without_complete_loss36',kept)]:
        for fraction in [.1,.2,.25]:
            point=profiles[0][:,indices].T;draws=profiles[1:][:,:,indices].transpose(2,0,1)
            result=lower_tail(point,draws,fraction);k=result['k']
            selected=np.argsort(draws,axis=0,kind='stable')[:k]
            tail_draws[f'{suite}_{fraction}']=result['replicates']
            for j,model in enumerate(models):
                tail_rows.append(dict(suite=suite,model=model,target_fraction=fraction,k=k,realized_fraction=result['fraction'],
                    estimate=float(result['point'][j]),low=float(result['low'][j]),high=float(result['high'][j]),
                    cutoff_gap=float(result['cutoff_gap'][j])))
                point_members=set(np.argsort(point[:,j],kind='stable')[:k])
                for local,global_index in enumerate(indices):
                    membership.append(dict(suite=suite,model=model,target_fraction=fraction,profile=codes[global_index],
                        point_member=local in point_members,bootstrap_membership=float(np.any(selected[:,:,j]==local,axis=0).mean())))
    write_csv(out/'own_lower_tail.csv',tail_rows);write_csv(out/'tail_membership.csv',membership)
    np.savez_compressed(out/'own_tail_draws.npz',models=models,**tail_draws)
    base=test@profile_weights(conditions,'base');compound=test@profile_weights(conditions,'compound')
    if not np.allclose(mixture_scores(base,compound,.35),profiles.mean(axis=2),atol=1e-10,rtol=0):
        raise ValueError('26/14 objective weighting does not recover profile macro')
    write_json(out/'mixture_envelope.json',mixture_envelope(models,base[0],compound[0]))
    mixture=[];paired=[]
    for weight in np.linspace(0,1,101):
        weight=float(round(weight,2))
        values=mixture_scores(base,compound,weight)
        for j,model in enumerate(models):mixture.append(dict(weight=float(weight),model=model,**interval(values[:,j])))
        for rgb,fused in pairs:paired.append(dict(weight=float(weight),model=models[fused],reference=models[rgb],**interval(values[:,fused]-values[:,rgb])))
    write_csv(out/'mixture_sensitivity.csv',mixture);write_csv(out/'mixture_paired_differences.csv',paired)
    interactions=[]
    for code in [c for c in codes if c.startswith('M')]:
        for severity in [1,2,3]:
            additive,multiplicative=interaction_draws(test,conditions,code,severity,engine.profiles)
            for j,model in enumerate(models):
                finite=np.isfinite(multiplicative[1:,j]);values=multiplicative[1:,j][finite]
                interactions.append(dict(model=model,profile=code,severity=severity,**interval(additive[:,j]),
                    multiplicative_point=float(multiplicative[0,j]) if np.isfinite(multiplicative[0,j]) else None,
                    multiplicative_low=float(np.quantile(values,.025)) if len(values) else None,
                    multiplicative_high=float(np.quantile(values,.975)) if len(values) else None,
                    valid_multiplicative_draws=int(finite.sum()),undefined_draws=int((~finite).sum()),
                    minimum_clean_draw_AP50=float(test[1:,j,conditions.index(('CLEAN',0))].min()),
                    multiplicative_range_conditioned_on_defined_draws=not finite.all()))
    write_csv(out/'interaction_references.csv',interactions)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--analysis',type=Path,required=True)
    ap.add_argument('--inference-manifest',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    data=load_closed_main(args.analysis)
    analysis=json.loads((args.analysis/'manifest.json').read_text());inference=json.loads(args.inference_manifest.read_text())
    if digest(args.inference_manifest)!=analysis['identity']['inference_manifest_sha256'] or inference['status']!='COMPLETE':
        raise ValueError('Closed parent inference identity changed')
    for name in ['multifailbench/corruptions/engine.py','configs/corruption_spec_v1.yaml']:
        if digest(SOURCE_ROOT/name)!=inference['identity']['source'][name]:raise ValueError('Measured intervention definitions changed')
    sources=['scripts/derive_campaign_v2.py','scripts/analyze_objective_sensitivity.py','multifailbench/campaign/diagnostics.py',
             'multifailbench/campaign/uncertainty.py','multifailbench/corruptions/engine.py','configs/corruption_spec_v1.yaml']
    identity=dict(analysis_manifest_sha256=digest(args.analysis/'manifest.json'),
        inference_manifest_sha256=digest(args.inference_manifest),source={n:digest(SOURCE_ROOT/n) for n in sources})
    args.out.mkdir(parents=True,exist_ok=args.resume);path=args.out/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['identity']!=identity:raise ValueError('Diagnostic resume identity changed')
        if old['status']=='COMPLETE':
            if any(digest(args.out/n)!=sha for n,sha in old['outputs'].items()):raise ValueError('Closed diagnostic payload changed')
            return
    state=dict(status='RUNNING',identity=identity,scope='Exploratory pointwise crossed-bootstrap diagnostics; no additional primary significance claims')
    write_json(path,state)
    try:
        derive(data,args.out)
        state.update(status='COMPLETE',n_boot=1000,models=data['models'],
            outputs={p.name:digest(p) for p in args.out.iterdir() if p.is_file() and p.name!='manifest.json'},
            limitations='Three training seeds; proxy scene groups; selected training epochs conditioned on; only predefined two-component failures; mixture weights are evaluation objectives, not physical frequencies')
    except BaseException as error:state.update(status='FAILED',error=repr(error));raise
    finally:write_json(path,state)
    print('CONTROLLED_EXPLORATORY_DIAGNOSTICS_COMPLETE',flush=True)


if __name__=='__main__':main()

"""Recompute aggregate results from relocated closed bootstrap shards.

Does not rerun detector inference, COCO matching or KAIST native GT matching.
Those require the separately recorded licensed inputs and native environments.
"""
import argparse
import csv
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from multifailbench.campaign.tasks import digest
from multifailbench.campaign.inference import physical_conditions
from multifailbench.campaign.diagnostics import load_closed_main
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from scripts.render_campaign_v2 import read_closed


def compare_values(left,right):
    if isinstance(left,dict):
        if not isinstance(right,dict) or set(left)!=set(right):raise ValueError('JSON keys differ')
        for key in left:compare_values(left[key],right[key])
    elif isinstance(left,list):
        if not isinstance(right,list) or len(left)!=len(right):raise ValueError('JSON axes differ')
        for a,b in zip(left,right):compare_values(a,b)
    elif isinstance(left,(int,float)) and not isinstance(left,bool):
        if not isinstance(right,(int,float)) or not np.isclose(left,right,rtol=0,atol=1e-10,equal_nan=True):raise ValueError('Numeric results differ')
    elif left!=right:raise ValueError('Metadata differs')


def compare_csv(left,right):
    with Path(left).open() as f:a=list(csv.DictReader(f))
    with Path(right).open() as f:b=list(csv.DictReader(f))
    if len(a)!=len(b):raise ValueError('CSV row coverage differs')
    for first,second in zip(a,b):
        if first.keys()!=second.keys():raise ValueError('CSV columns differ')
        for key in first:
            try:x=float(first[key]);y=float(second[key])
            except ValueError:
                if first[key]!=second[key]:raise ValueError('CSV labels differ')
            else:
                if not np.isclose(x,y,rtol=0,atol=1e-10,equal_nan=True):raise ValueError('CSV numerical results differ')


def miss_rate_from_recall(recall):
    return float(np.exp(np.log(np.clip(1-np.asarray(recall,float),1e-10,1)).mean())*100)


def compare_file(first,second):
    if first.suffix=='.csv':compare_csv(first,second)
    elif first.suffix=='.json':compare_values(json.loads(first.read_text()),json.loads(second.read_text()))
    elif first.suffix=='.npz':
        with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
            if set(a.files)!=set(b.files):raise ValueError('Array keys differ')
            for key in a.files:
                x=a[key];y=b[key]
                if x.shape!=y.shape:raise ValueError('Array shapes differ')
                numeric=np.issubdtype(x.dtype,np.number)
                if not (np.allclose(x,y,rtol=0,atol=1e-10,equal_nan=True) if numeric else np.array_equal(x,y)):
                    raise ValueError('Array values differ: '+key)
    else:raise ValueError('Unsupported evidence payload')


def verified_shards(folder,expected):
    seals=list((folder/'shards').glob('*.analysis.json'))
    if len(seals)!=expected:raise ValueError('Incomplete relocated shard inventory')
    for seal in seals:
        record=json.loads(seal.read_text())
        if record['status']!='COMPLETE':raise ValueError('Unclosed bootstrap shard')
        for name,sha in record['outputs'].items():
            if Path(name).name!=name or digest(folder/'shards'/name)!=sha:raise ValueError('Bootstrap shard hash changed')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('evidence',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    evidence=a.evidence.resolve();a.out.mkdir(parents=True,exist_ok=False);deadline=time.time()+7200;conditions=MultiFailCorruptionEngine().list_all_conditions()
    physical=physical_conditions(conditions,[0,1,2]);report={};started=time.time()
    for key,number in [('main',698),('kaist',349),('llvip',349)]:
        original=evidence/'statistics'/key;state=read_closed(original,number);verified_shards(original,number)
        out=a.out/key;out.mkdir();(out/'shards').symlink_to(original/'shards',target_is_directory=True)
        resampling=evidence/'statistics'/('plan' if key=='main' else key+'-plan');plan=json.loads((resampling/'manifest.json').read_text())
        if digest(resampling/'draws.npz')!=plan['draws_sha256']:raise ValueError('Relocated draw hash changed')
        models=state['models'] if key=='main' else plan['models']
        tasks=[dict(split=split,code=c,severity=s,replicate=r) for split in (['val','test'] if key=='main' else ['test']) for c,s,r in physical]
        args=SimpleNamespace(out=out,resampling=resampling)
        if key=='main':
            from scripts.analyze_campaign_v2 import finish
            finish(args,plan,models,conditions,tasks,{},deadline)
        else:
            from scripts.analyze_external_v2 import summarize
            summarize(args,plan,models,conditions,tasks,{},deadline)
        checked=[]
        for name in state['outputs']:
            if name in ['kaist_clean_reasonable_MR.csv','kaist_mr_protocol.json']:continue
            compare_file(original/name,out/name);checked.append(name)
        report[key]=dict(payloads_verified=checked,source_manifest_sha256=digest(original/'manifest.json'))
        print('RELOCATED_AGGREGATE_PARITY',key,len(checked),flush=True)
    from scripts.derive_campaign_v2 import derive
    diag=a.out/'diagnostics';diag.mkdir();derive(load_closed_main(evidence/'statistics/main'),diag)
    state=read_closed(evidence/'statistics/diagnostics')
    for name in state['outputs']:compare_file(evidence/'statistics/diagnostics'/name,diag/name)
    report['diagnostics']=dict(payloads_verified=list(state['outputs']))
    protocol=json.loads((evidence/'statistics/kaist/kaist_mr_protocol.json').read_text())
    for row in protocol['results']:
        result=row['result']
        if not np.isclose(miss_rate_from_recall(result['sampled_recall']),result['MR_percent'],rtol=0,atol=1e-10):raise ValueError('Saved-recall MR aggregation differs')
    result=dict(status='PASS',elapsed_seconds=time.time()-started,absolute_tolerance=1e-10,relative_tolerance=0,
        verified=report,kaist_MR='All18miss-rate aggregates reproduce from saved sampled recalls; native matching not repeated',
        scope='Reaggregation of closed bootstrap/metric shards and diagnostics; detector predictions and COCO/native matching require separate licensed assets')
    (a.out/'REPRODUCTION_REPORT.json').write_text(json.dumps(result,indent=2)+'\n');print('RELOCATED_REPRODUCTION_PASS',flush=True)


if __name__=='__main__':main()

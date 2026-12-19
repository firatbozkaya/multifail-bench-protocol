"""Exploratory finite-suite objective/reference analyses from sealed paired AP draws."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def lower_tail(point, draws, alpha):
    point,draws=np.asarray(point,float),np.asarray(draws,float)
    if (not 0<alpha<=1 or point.ndim!=2 or draws.ndim!=3 or draws.shape[0]!=point.shape[0]
            or draws.shape[2]!=point.shape[1] or not point.size or not np.isfinite(point).all()
            or not np.isfinite(draws).all()):
        raise ValueError('Finite paired profile points/draws and alpha in(0,1] required')
    k=int(np.ceil(alpha*len(point)))
    value=np.sort(point,axis=0)[:k].mean(axis=0)
    rep=np.sort(draws,axis=0)[:k].mean(axis=0)
    gap=np.sort(point,axis=0)[k]-np.sort(point,axis=0)[k-1] if k<len(point) else np.full(point.shape[1],np.nan)
    return dict(k=k,fraction=k/len(point),point=value,replicates=rep,
                low=np.quantile(rep,.025,axis=0),high=np.quantile(rep,.975,axis=0),cutoff_gap=gap)


def mixture_scores(base,compound,weight):
    if not 0<=weight<=1:raise ValueError('Weight outside[0,1]')
    base,compound=np.asarray(base,float),np.asarray(compound,float)
    if base.shape!=compound.shape or not np.isfinite(base).all() or not np.isfinite(compound).all():raise ValueError('Incompatible finite scores')
    return (1-weight)*base+weight*compound


def mixture_envelope(models,base,compound):
    base,compound=np.asarray(base,float),np.asarray(compound,float)
    if base.ndim!=1 or base.shape!=compound.shape or len(models)!=len(base) or len(set(models))!=len(models) or not np.isfinite([base,compound]).all():raise ValueError('Invalid configuration lines')
    slope=compound-base;cuts=[0.,1.];tol=1e-10
    for i in range(len(models)):
        for j in range(i):
            if slope[i]!=slope[j]:
                cross=(base[j]-base[i])/(slope[i]-slope[j])
                if 0<cross<1:cuts.append(float(cross))
    cuts=sorted(set(cuts))
    def choices(weight):
        v=mixture_scores(base,compound,weight)
        return sorted(str(models[j]) for j in range(len(models)) if abs(v[j]-v.max())<=tol)
    segments=[]
    for left,right in zip(cuts,cuts[1:]):
        tied=choices((left+right)/2)
        if segments and segments[-1]['co_optimal']==tied:segments[-1]['high']=right
        else:segments.append(dict(low=left,high=right,model=tied[0],co_optimal=tied))
    boundaries=[]
    for i,x in enumerate(cuts):
        tied=choices(x)
        if x in (0.,1.) or tied!=choices((cuts[i-1]+x)/2) or tied!=choices((x+cuts[i+1])/2):
            boundaries.append(dict(weight=x,co_optimal=tied))
    return dict(segments=segments,boundaries=boundaries,tie_tolerance_AP_points=tol)



def sign_class(values,tolerance=1e-8):
    values=np.asarray(values,float)
    return np.where(np.abs(values)<=tolerance,0,np.sign(values))


def reference_contrasts(clean,a,b,ab):
    clean,a,b,ab=np.broadcast_arrays(*[np.asarray(x,float) for x in [clean,a,b,ab]])
    if not np.isfinite([clean,a,b,ab]).all():raise ValueError('Finite scores required')
    expected=np.full(clean.shape,np.nan)
    np.divide(a*b,clean,out=expected,where=clean>0)
    return ab-a-b+clean,ab-expected


def validate_file_identity(path,expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise ValueError('Frozen analysis-definition source changed: '+str(path))


def validate_paired_arrays(reference,z,condition):
    for key in ['models','image_ids','pairing_fingerprint','seed','n_boot','n_clusters']:
        if key not in z or not np.array_equal(reference[key],z[key]):raise ValueError('Paired identity mismatch: '+key)
    if z['condition'].tolist()!=[condition[0],str(condition[1])]:raise ValueError('Condition identity mismatch')
    if z['point'].shape!=(len(z['models']),) or z['replicates'].shape!=(int(z['n_boot']),len(z['models'])):raise ValueError('Array support mismatch')
    if not np.isfinite(z['point']).all() or not np.isfinite(z['replicates']).all():raise ValueError('Nonfinite AP data')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    root,out=a.run.resolve(),a.out;out.mkdir(parents=True,exist_ok=True)
    receipt_path=root.parents[2]/'statistics-receipts/main.sha256'
    receipt={path:digest for line in receipt_path.read_text().splitlines() for digest,path in [line.split(None,1)]}
    registered=[Path(p).parent for p in receipt if p.endswith('/benchmarks/M3FD/full/manifest.json')]
    if len(registered)!=1:raise ValueError('Ambiguous primary receipt')
    sources={}
    def record(p,sealed=False):
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if sealed and receipt.get(str(registered[0]/p.relative_to(root)))!=h:raise ValueError('Sealed source mismatch: '+str(p))
        sources[str(p)]=dict(sha256=h,original_statistics_receipt_sealed=sealed)
    record(root/'manifest.json',True);m=json.loads((root/'manifest.json').read_text())
    from multifailbench.corruptions.engine import MultiFailCorruptionEngine
    engine=MultiFailCorruptionEngine()
    for path,expected in [('configs/corruption_spec_v1.yaml',m['spec_sha256']),('multifailbench/corruptions/engine.py',m['source_sha256']['multifailbench/corruptions/engine.py'])]:
        validate_file_identity(Path(path),expected);record(Path(path))
    if m['subset'] or m['split']!='test' or len(m['image_ids'])!=825 or len(m['conditions'])!=117 or set(map(tuple,m['conditions']))!=set(engine.list_all_conditions()):raise ValueError('Wrong/incomplete primary support')
    points={};draws={};points95={};first=None
    for code,sev in m['conditions']:
        p=root/'bootstrap_conditions'/f'{code}_{sev}.npz';record(p,True)
        with np.load(p) as z0:z={k:z0[k].copy() for k in z0.files}
        if first is None:first=z
        validate_paired_arrays(first,z,(code,sev))
        if int(z['seed'])!=42 or int(z['n_boot'])!=1000 or z['image_ids'].tolist()!=m['image_ids']:raise ValueError('Wrong admitted bootstrap support')
        points[(code,sev)]=z['point'];draws[(code,sev)]=z['replicates']
        models=[str(x) for x in z['models']];metric_records={}
        if len(models)!=20 or set(models)!={f+'::'+v for f in m['models'] for v in m['variant_names']}:raise ValueError('Missing/duplicate primary configurations')
        for family in m['models']:
            f=root/f'{family}_{code}_{sev}.metrics.json';record(f)
            r=json.loads(f.read_text())
            if (r['family'],r['code'],r['severity'],r['n_images'])!=(family,code,sev,825) or set(r['metrics'])!=set(m['variant_names']):raise ValueError('Per-condition metric identity mismatch')
            metric_records[family]=r['metrics']
        values=[]
        for j,model in enumerate(models):
            family,rule=model.split('::');metrics=metric_records[family][rule]
            if not np.isclose(metrics['mAP_50'],z['point'][j],rtol=0,atol=1e-9):raise ValueError('Metric AP50 disagrees with sealed point')
            values.append(metrics['mAP_50_95'])
        points95[(code,sev)]=np.asarray(values,float)
    codes=sorted(set(c for c,s in points if c!='CLEAN'))
    profile_points=np.array([np.mean([v for (code,sev),v in points.items() if code==c],axis=0) for c in codes])
    profile_draws=np.array([np.mean([v for (code,sev),v in draws.items() if code==c],axis=0) for c in codes])
    profile95=np.array([np.mean([v for (code,sev),v in points95.items() if code==c],axis=0) for c in codes])
    record(root/'summary.csv',True);summary=pd.read_csv(root/'summary.csv').set_index('model')
    for j,model in enumerate(models):
        row=summary.loc[model.replace('::','_',1)]
        for value,key in [(points95[('CLEAN',0)][j],'clean_AP50_95'),(profile95[:,j].mean(),'profile_macro_AP50_95'),(min(v[j] for k,v in points95.items() if k[0]!='CLEAN'),'worst_AP50_95')]:
            if not np.isclose(value,row[key],rtol=0,atol=1e-9):raise ValueError('AP50:95 summary reconciliation failed')
    np.savez_compressed(out/'paired_profile_inputs.npz',models=models,profiles=codes,point=profile_points,replicates=profile_draws,point_AP50_95=profile95)
    tails=[];members=[];saved={}
    for suite,indices in [('full40',list(range(40))),('no_complete_loss36',[i for i,c in enumerate(codes) if c not in ['S01','S02','M12','M13']])]:
        p,rep,p95=profile_points[indices],profile_draws[indices],profile95[indices]
        for alpha in [.05,.10,.20]:
            r=lower_tail(p,rep,alpha);k=r['k'];tail95=np.sort(p95,axis=0)[:k].mean(axis=0)
            selected=np.argsort(rep,axis=0,kind='stable')[:k]
            saved[suite+'_'+str(alpha)]=r['replicates']
            for j,model in enumerate(models):
                tails.append(dict(suite=suite,model=model,target_fraction=alpha,k=k,realized_fraction=r['fraction'],tail_AP50=r['point'][j],CI95_low=r['low'][j],CI95_high=r['high'][j],tail_AP50_95=tail95[j],point_cutoff_gap_AP50=r['cutoff_gap'][j],interval='approximate pointwise percentile; ties/proxy groups may limit coverage'))
                for local,global_index in enumerate(indices):members.append(dict(suite=suite,model=model,target_fraction=alpha,profile=codes[global_index],point_in_tail=bool(local in np.argsort(p[:,j],kind='stable')[:k]),bootstrap_membership_fraction=float(np.any(selected[:,:,j]==local,axis=0).mean())))
    pd.DataFrame(tails).to_csv(out/'lower_tail_results.csv',index=False);pd.DataFrame(members).to_csv(out/'tail_membership.csv',index=False)
    np.savez_compressed(out/'tail_paired_replicates.npz',models=models,**saved)
    base=[i for i,c in enumerate(codes) if not c.startswith('M')];compound=[i for i,c in enumerate(codes) if c.startswith('M')]
    b,c=profile_points[base].mean(axis=0),profile_points[compound].mean(axis=0)
    rb,rc=profile_draws[base].mean(axis=0),profile_draws[compound].mean(axis=0)
    if not np.allclose(mixture_scores(b,c,.35),profile_points.mean(axis=0),rtol=0,atol=1e-10):raise ValueError('Default mixture does not recover macro')
    envelope=mixture_envelope(models,b,c);(out/'mixture_envelope.json').write_text(json.dumps(envelope,indent=2)+'\n')
    mix=[]
    left,right=models.index('yolo11m::rgb'),models.index('yolo11m::late_nms')
    for weight in np.linspace(0,1,101):
        value=mixture_scores(b,c,float(weight));rep=mixture_scores(rb,rc,float(weight));delta=rep[:,right]-rep[:,left]
        for j,model in enumerate(models):mix.append(dict(weight=weight,model=model,AP50=value[j],CI95_low=np.quantile(rep[:,j],.025),CI95_high=np.quantile(rep[:,j],.975),nms_minus_rgb=value[right]-value[left],paired_delta_low=np.quantile(delta,.025),paired_delta_high=np.quantile(delta,.975)))
    pd.DataFrame(mix).to_csv(out/'mixture_sensitivity.csv',index=False)
    contrasts=[]
    for code,spec in engine.profiles.items():
        if not code.startswith('M'):continue
        ca,cb=spec['components']
        for sev in [1,2,3]:
            sa=1 if engine.profiles[ca].get('binary_only') else sev;sb=1 if engine.profiles[cb].get('binary_only') else sev
            keys=[('CLEAN',0),(ca,sa),(cb,sb),(code,sev)]
            add,mult=reference_contrasts(*[points[k] for k in keys]);ra,rm=reference_contrasts(*[draws[k] for k in keys])
            for j,model in enumerate(models):
                valid=np.isfinite(rm[:,j]);vals=rm[valid,j]
                contrasts.append(dict(model=model,profile=code,severity=sev,additive=add[j],add_low=np.quantile(ra[:,j],.025),add_high=np.quantile(ra[:,j],.975),multiplicative=mult[j],mult_low=np.quantile(vals,.025) if len(vals) else np.nan,mult_high=np.quantile(vals,.975) if len(vals) else np.nan,valid_multiplicative_draws=len(vals),undefined_draws=1000-len(vals),minimum_clean_draw_AP50=draws[('CLEAN',0)][:,j].min(),point_sign_agrees=bool(sign_class(add[j])==sign_class(mult[j])) if np.isfinite(mult[j]) else None))
    pd.DataFrame(contrasts).to_csv(out/'interaction_reference_sensitivity.csv',index=False)
    # Secondary image-support sensitivity has point estimates only (no borrowed draws).
    support_file=root/'conservative640_AP50.csv';record(support_file,True)
    support=pd.read_csv(support_file)
    if len(support)!=117*20 or support.duplicated(['model','code','severity']).any() or set(support.model)!=set(models) or set(support.n_images)!={640}:raise ValueError('Incomplete conservative support')
    for model,part in support.groupby('model'):
        if set(zip(part.code,part.severity))!=set(map(tuple,m['conditions'])):raise ValueError('Conservative condition coverage mismatch')
    p640=support[support.code!='CLEAN'].groupby(['model','code']).AP50.mean().unstack().reindex(index=models,columns=codes)
    if not np.isfinite(p640.values).all():raise ValueError('Undefined conservative profile score')
    tail640=np.sort(p640.values,axis=1)[:,:4].mean(axis=1)
    support_report=pd.DataFrame(dict(model=models,n_images=640,k=4,tail4_AP50=tail640,profile_macro_AP50=p640.mean(axis=1).values))
    support_report.to_csv(out/'conservative640_tail_points.csv',index=False)
    # Fixed-model exploratory paired tail comparison; own tails can differ.
    primary=next(v for v in saved if v=='full40_0.1');r=pd.DataFrame(tails);q=r[(r.suite=='full40')&(r.target_fraction==.1)].set_index('model')
    best=str(q.tail_AP50.idxmax());j=models.index(best);i=models.index('yolo11m::late_nms');d=saved[primary][:,j]-saved[primary][:,i]
    report=dict(scope='post-hoc fixed-inventory objective/reference sensitivity; no new selection-benefit test',models=models,profiles=codes,source_sha256=sources,mean_leader=str(models[np.argmax(profile_points.mean(axis=0))]),tail4_leader=best,tail4_leader_point=float(q.loc[best,'tail_AP50']),mean_leader_tail4=float(q.loc['yolo11m::late_nms','tail_AP50']),tail4_difference=float(q.loc[best,'tail_AP50']-q.loc['yolo11m::late_nms','tail_AP50']),tail4_difference_CI95=[float(np.quantile(d,.025)),float(np.quantile(d,.975))],mixture_envelope=envelope,tail_note='Each model has its own worst-k set; within-draw re-sorting; boundary ties can limit percentile coverage',AP50_95_provenance='Fresh conditionJSON hashes; AP50 checked against sealed points; AP50:95 clean/macro/min checked against sealed summary; point-only tail sorted by own AP50:95',gpu_used=False,new_detector_inference=False)
    report['conservative640_tail4_leaders']=[models[i] for i in range(20) if abs(tail640[i]-tail640.max())<=1e-10]
    report['conservative640_tail4_best']=float(tail640.max())
    report['conservative640_meanleader_tail4']=float(tail640[models.index('yolo11m::late_nms')])
    report['sign_tolerance_AP_points']=1e-8
    report['source_sha256'][str(Path(__file__).resolve())]=dict(sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),original_statistics_receipt_sealed=False)
    (out/'analysis_identity.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['mean_leader','tail4_leader','tail4_leader_point','mean_leader_tail4','tail4_difference','tail4_difference_CI95','mixture_envelope']},indent=2))

if __name__=='__main__':main()

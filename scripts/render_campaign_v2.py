"""Render only sealed controlled/full-external evidence; no detector execution."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_closed(folder,expected=None):
    folder=Path(folder);state=json.loads((folder/'manifest.json').read_text())
    if state.get('status')!='COMPLETE' or state.get('n_boot')!=1000 or not state.get('outputs'):
        raise ValueError('Reporting requires a complete1000draw analysis')
    if expected is not None and len(state.get('completed',[]))!=expected:raise ValueError('Analysis coverage mismatch')
    for name,digest in state['outputs'].items():
        if sha(folder/name)!=digest:raise ValueError('Registered output hash mismatch: '+name)
    return state


def combine_tail_rows(main,own):
    indexed={r['model']:r for r in own if r['suite']=='full40' and float(r['target_fraction'])==.1}
    return [dict(model=r['model'],own=float(indexed[r['model']]['estimate']),
                 own_low=float(indexed[r['model']]['low']),own_high=float(indexed[r['model']]['high']),
                 common=float(r['objective_four_profile_tail']),common_low=float(r['tail_low']),common_high=float(r['tail_high'])) for r in main]


def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def label(model):
    names={'gm::paired':'GM-DETR','ica::paired':'ICAFusion','deformcat::paired':'DeformCAT',
           'deformcat-published::paired::published':'DeformCAT (published)'}
    if model in names:return names[model]
    bits=model.split('::');family=bits[0].replace('yolo','YOLO');rule={'rgb':'RGB','ir':'IR','late_nms':'NMS','late_wbf':'WBF','late_wbf_valid':'WBF + flag'}[bits[1]]
    return family+' / '+rule


def fmt(value):
    try:return f'{float(value):.2f}' if np.isfinite(float(value)) else '--'
    except (TypeError,ValueError):return '--'


def interval(value,low,high):return f'{fmt(value)} [{fmt(low)}, {fmt(high)}]'


def table(headers,data,align=None):
    # Bold observed points only; ranges and descriptive FNR are never ranked.
    ranked={'Clean','Macro [range]','Cmpd.','Min.','AP50:95',
            'Own lowest four [range]','Common four [range]', 'Macro [95\\% range]',
            'People','Car','Bus','Motorcycle','Lamp','Truck','Small','Medium','Large'}
    lower=headers==['Configuration','All','Day','Night']
    columns=[i for i,h in enumerate(headers) if h in ranked or (lower and i>0)]
    data=[list(row) for row in data]
    groups={row[0] for row in data} if headers[0]=='Dataset' else {None}
    for group in groups:
        indices=[i for i,r in enumerate(data) if group is None or r[0]==group]
        for col in columns:
            values={i:float(str(data[i][col]).split()[0]) for i in indices if str(data[i][col])!='--'}
            if not values:continue
            best=(min if lower else max)(values.values())
            for i,value in values.items():
                if value==best:
                    data[i][col]=re.sub(r'^(-?\d+(?:\.\d+)?)',lambda m:r'\textbf{'+m[0]+'}',str(data[i][col]))
    align=align or 'l'+'r'*(len(headers)-1)
    return '\\begin{tabular}{'+align+'}\n\\toprule\n'+' & '.join(headers)+' \\\\\n\\midrule\n'+''.join(' & '.join(map(str,row))+' \\\\\n' for row in data)+'\\bottomrule\n\\end{tabular}\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--paper',type=Path,default=Path('paper_archive'));args=ap.parse_args()
    run=args.run;paper=args.paper;paper.mkdir(exist_ok=True,parents=True);generated=[];evidence={}
    for key,count in [('main',698),('diagnostics',None),('kaist',349),('llvip',349)]:
        read_closed(run/'statistics'/key,count);evidence[key]=sha(run/'statistics'/key/'manifest.json')
    def save(name,text):
        p=paper/name;p.write_text(text);generated.append(p)
    mainrows=rows(run/'statistics/main/model_summary.csv');contrasts=rows(run/'statistics/main/primary_contrasts.csv')
    with np.load(run/'statistics/main/hierarchical_arrays.npz',allow_pickle=False) as data:
        models=data['models'].tolist();conditions=[(v.split(':')[0],int(v.split(':')[1])) for v in data['conditions']]
        values=data['test'];saved_contrasts=data['contrasts']
    if values.shape!=(1001,13,117) or models!=[r['model'] for r in mainrows] or not np.isfinite(values).all():raise ValueError('Incomplete controlled tensor')
    from multifailbench.campaign.uncertainty import profile_weights
    compound=values@profile_weights(conditions,'compound');base=values@profile_weights(conditions,'base')
    macro=values@profile_weights(conditions,'all')
    for i,row in enumerate(mainrows):
        if not np.isclose(float(row['profile_macro_AP50']),macro[0,i],atol=1e-10,rtol=0):raise ValueError('Summary/array mismatch')
    for i,row in enumerate(contrasts):
        if not np.isclose(float(row['estimate']),saved_contrasts[0,i],atol=1e-10,rtol=0):raise ValueError('Primary contrast mismatch')
    detailrows=rows(run/'statistics/main/condition_results.csv')
    detail_lookup={(r['model'],r['code'],int(r['severity'])):r for r in detailrows}
    macro_weights=profile_weights(conditions,'all')
    macro_ap95={m:sum(w*float(detail_lookup[m,c,s]['mAP_50_95']) for (c,s),w in zip(conditions,macro_weights) if w>0) for m in models}
    save('controlled_summary_table.tex',table(['Configuration','Clean','Macro [range]','Cmpd.','Min.','AP50:95'],[
        [label(r['model']),fmt(r['clean_AP50']),interval(r['profile_macro_AP50'],r['macro_low'],r['macro_high']),fmt(compound[0,i]),fmt(r['worst_condition_AP50']),fmt(macro_ap95[r['model']])] for i,r in enumerate(mainrows)]))
    save('controlled_primary_table.tex',table(['Fixed primary contrast','Estimate','Simultaneous 95\\% range'],[
        [name,fmt(r['estimate']),f"[{fmt(r['simultaneous_low'])}, {fmt(r['simultaneous_high'])}]"] for name,r in zip(
            ['YOLO11n: NMS minus RGB','YOLO26n: NMS minus RGB','Full minus clean selection regret'],contrasts)],'lrr'))
    tails=combine_tail_rows(mainrows,rows(run/'statistics/diagnostics/own_lower_tail.csv'))
    save('controlled_tail_table.tex',table(['Configuration','Own lowest four [range]','Common four [range]'],[
        [label(r['model']),interval(r['own'],r['own_low'],r['own_high']),interval(r['common'],r['common_low'],r['common_high'])] for r in tails]))
    external=[]
    for dataset in ['kaist','llvip']:
        for row in rows(run/f'statistics/{dataset}/model_summary.csv'):
            external.append([dataset.upper(),label(row['model']),fmt(row['clean_AP50']),interval(row['profile_macro_AP50'],row['macro_low'],row['macro_high'])])
    save('controlled_external_table.tex',table(['Dataset','Configuration','Clean','Macro [95\\% range]'],external,'llrr'))
    mr=rows(run/'statistics/kaist/kaist_clean_reasonable_MR.csv');mrmodels=list(dict.fromkeys(r['model'] for r in mr));mrindex={(r['model'],r['subset']):r for r in mr}
    save('controlled_mr_table.tex',table(['Configuration','All','Day','Night'],[[label(m),*[fmt(mrindex[m,s]['MR_percent']) for s in ['all','day','night']]] for m in mrmodels]))
    exclusion=rows(run/'statistics/diagnostics/complete_loss_exclusion.csv')
    save('controlled_exclusion_table.tex',table(['Fusion configuration','Full40 delta','Without loss36 [range]'],[
        [label(r['model']),fmt(r['full40_difference']),interval(r['estimate'],r['low'],r['high'])] for r in exclusion]))
    # Class and size points average over the same frozen profile objective.
    classes=rows(run/'statistics/main/class_condition_results.csv');classindex={(r['model'],r['code'],int(r['severity']),int(r['category'])):float(r['AP50']) for r in classes}
    weights=profile_weights(conditions,'all');names=['People','Car','Bus','Motorcycle','Lamp','Truck']
    save('controlled_class_table.tex',table(['Configuration',*names],[[label(m),*[fmt(sum(weights[k]*classindex[m,c,s,j] for k,(c,s) in enumerate(conditions))) for j in range(6)]] for m in models]))
    details=rows(run/'statistics/main/condition_results.csv');detailindex={(r['model'],r['code'],int(r['severity'])):r for r in details}
    def metric(m,key):
        vals=[detailindex[m,c,s][key] for (c,s),w in zip(conditions,weights) if w>0]
        if any(v=='' for v in vals):return '--'
        return fmt(sum(w*float(detailindex[m,c,s][key]) for (c,s),w in zip(conditions,weights) if w>0))
    save('controlled_size_table.tex',table(['Configuration','AP50:95','Small','Medium','Large','FNR'],[
        [label(m),*[metric(m,k) for k in ['mAP_50_95','AP_S_50_95','AP_M_50_95','AP_L_50_95','overall_fnr']]] for m in models]))
    save('controlled_strict_table.tex',table(['Configuration','Min delta','Max delta','Zero-area count'],[
        [label(m),fmt(min(float(r['strict_minus_positive_box_AP50']) for r in details if r['model']==m)),
         fmt(max(float(r['strict_minus_positive_box_AP50']) for r in details if r['model']==m)),
         fmt(max(float(r['mean_zero_area_detections']) for r in details if r['model']==m))] for m in models]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42})
    figures=paper/'figures';figures.mkdir(exist_ok=True)
    def figure(fig,name):
        fig.tight_layout(pad=.7)
        for ext in ['pdf','png']:
            p=figures/(name+'.'+ext);fig.savefig(p,dpi=600,bbox_inches='tight');generated.append(p)
        plt.close(fig)
    order=np.argsort(macro[0]);fig,ax=plt.subplots(figsize=(6.4,4.5));y=np.arange(13)
    clean=np.array([float(r['clean_AP50']) for r in mainrows]);lo=np.array([float(r['macro_low']) for r in mainrows]);hi=np.array([float(r['macro_high']) for r in mainrows])
    for i,j in enumerate(order):ax.plot([macro[0,j],clean[j]],[i,i],color='#b9c1c9',lw=1.1)
    ax.errorbar(macro[0,order],y,xerr=[macro[0,order]-lo[order],hi[order]-macro[0,order]],fmt='o',color='#176b87',capsize=2,label='Profile macro; pointwise 95% range')
    ax.scatter(clean[order],y,marker='^',s=25,color='#bc5c28',label='Clean point')
    ax.set(yticks=y,yticklabels=[label(models[i]) for i in order],xlabel='AP50 (0–100)',xlim=(0,100));ax.grid(axis='x',alpha=.18)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=9,frameon=False)
    figure(fig,'controlled_objectives')
    codes=list(dict.fromkeys(c for c,s in conditions if c!='CLEAN'))
    profile=np.stack([values[0,:,[k for k,(c,s) in enumerate(conditions) if c==code]].mean(axis=0) for code in codes],axis=1)
    if profile.shape!=(13,40):raise ValueError('Heatmap axes changed')
    if not np.allclose(profile.mean(axis=1),macro[0],rtol=0,atol=1e-10):raise ValueError('Heatmap/macro objective mismatch')
    # Four panels retain all 520 points while giving each profile a readable column.
    fig,axes=plt.subplots(2,2,figsize=(7.1,6.2),layout='constrained',sharey=True)
    compact=lambda m:label(m).replace('YOLO11n','11n').replace('YOLO26n','26n').replace('WBF + flag','WBF+flag')
    groups=[('R','(a) RGB appearance'),('T','(b) Thermal artifacts'),
            ('S','(c) Availability / alignment'),('M','(d) Compound failures')]
    for ax,(prefix,title) in zip(axes.flat,groups):
        selected=[i for i,c in enumerate(codes) if c.startswith(prefix)]
        im=ax.imshow(profile[:,selected],aspect='auto',vmin=0,vmax=100,cmap='viridis')
        ax.set_xticks(range(len(selected)),[codes[i] for i in selected])
        ax.set_yticks(range(13),[compact(m) for m in models])
        ax.tick_params(axis='both',labelsize=10,length=2)
        ax.tick_params(axis='x',labelrotation=90)
        ax.set_title(title,fontsize=11.2,pad=7)
    fig.colorbar(im,ax=axes.ravel().tolist(),location='bottom',shrink=.78,
                 fraction=.045,pad=.035,label='Profile-mean AP50 (0–100)')
    from render_unified_analysis import audit_text
    layout=audit_text(fig)
    (paper/'profile_layout.json').write_text(json.dumps(dict(status='PASS',n_panels=4,n_cells=520,
        n_profiles=40,n_configurations=13,text_geometry=layout),indent=2)+'\n')
    for ext in ['pdf','png']:
        target=figures/('controlled_profiles.'+ext)
        fig.savefig(target,dpi=600);generated.append(target)
    plt.close(fig)
    report=dict(status='COMPLETE_RENDERED_CAMPAIGN',generator_sha256=sha(__file__),source_manifests=evidence,n_boot=1000,n_models=13,n_test_images=840,
        outputs={str(p.relative_to(paper)):sha(p) for p in generated},
        scope='Tables/figures generated from verified sealed analyses; manuscript integration and final author review are separate',submission_ready=False)
    (paper/'campaign_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Rendered',len(generated),'artifacts from four verified analysis manifests')


if __name__=='__main__':main()

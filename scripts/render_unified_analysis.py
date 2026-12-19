"""Evidence-backed article diagnostics; never runs a detector or changes a sealed result."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from render_campaign_v2 import read_closed, rows, table, label, sha
from render_review_diagnostics import exclusion_weights, gain_above_clean, pool_comparison
from multifailbench.campaign.uncertainty import profile_weights


def audit_text(fig):
    """Check visible text bounds and pairwise intersections in the actual renderer."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Matplotlib keeps Text objects for ticks outside the displayed limits;
    # Axis.draw suppresses those ticks, so they are not rendered text.
    suppressed = set()
    for ax in fig.axes:
        for axis in [ax.xaxis, ax.yaxis]:
            low, high = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if tick.get_loc() < low-1e-10 or tick.get_loc() > high+1e-10:
                    suppressed.update([id(tick.label1),id(tick.label2)])
    items = []
    for item in fig.findobj(match=Text):
        if id(item) not in suppressed and item.get_visible() and item.get_text().strip():
            box = item.get_window_extent(renderer)
            if box.width and box.height:
                items.append((item.get_text(), box))
    outside, collisions = [], []
    for text, b in items:
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height:
            outside.append(text)
    for i, (a, x) in enumerate(items):
        for b, y in items[i+1:]:
            if min(x.x1, y.x1)-max(x.x0, y.x0) > 1 and min(x.y1, y.y1)-max(x.y0, y.y0) > 1:
                collisions.append([a, b])
    if outside or collisions:
        raise ValueError(dict(outside=outside, text_collisions=collisions))
    return dict(visible_texts=len(items), outside=outside, text_collisions=collisions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--paper', type=Path, default=Path('paper_archive'))
    args = ap.parse_args()
    run, paper = args.run, args.paper
    parents = {key: read_closed(run/'statistics'/key) for key in ['main','diagnostics']}
    source = run/'statistics/main/hierarchical_arrays.npz'
    with np.load(source, allow_pickle=False) as data:
        values, validation = data['test'], data['validation']
        models = data['models'].tolist()
        conditions = [(s.split(':')[0],int(s.split(':')[1])) for s in data['conditions']]
    assert values.shape == validation.shape == (1001,13,117)
    diagnostics = json.loads((paper/'review_diagnostics.json').read_text())
    outputs, geometry = {}, {}
    def save_text(name, text):
        target = paper/name
        target.write_text(text)
        outputs[name] = sha(target)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.labelsize':10, 'axes.titlesize':11,
                         'xtick.labelsize':9, 'ytick.labelsize':9, 'pdf.fonttype':42})
    def save_fig(fig, name):
        geometry[name] = audit_text(fig)
        for ext in ['pdf','png']:
            target = paper/'figures'/f'{name}.{ext}'
            fig.savefig(target, dpi=300)
            outputs[str(target.relative_to(paper))] = sha(target)
        plt.close(fig)
    excluded = frozenset(['S01','S02','M12','M13'])
    primary = rows(run/'statistics/main/primary_contrasts.csv')
    exclusion = {r['model']:r for r in rows(run/'statistics/diagnostics/complete_loss_exclusion.csv')}
    gain_rows = []
    for family in ['yolo11n','yolo26n']:
        rgb, nms = [models.index(family+'::'+r) for r in ['rgb','late_nms']]
        for remove, suite in [(frozenset(),'full40'),(excluded,'without_complete_loss36')]:
            draws = gain_above_clean(values, conditions, rgb, nms, remove)
            entry = next(r for r in diagnostics['gain_above_clean'] if r['family']==family and r['suite']==suite)
            np.testing.assert_allclose([entry[k] for k in ['estimate','low','high']],
                                      [draws[0],*np.percentile(draws[1:],[2.5,97.5])], atol=1e-10)
            raw = primary[0 if family=='yolo11n' else 1] if not remove else exclusion[family+'::late_nms']
            lo, hi = ('simultaneous_low','simultaneous_high') if not remove else ('low','high')
            gain_rows.append(dict(family=family, suite=suite, raw=[float(raw[k]) for k in ['estimate',lo,hi]],
                                  adjusted=[entry[k] for k in ['estimate','low','high']]))
    fig, axs = plt.subplots(1,2,figsize=(7.1,3.5),layout='constrained',sharey=True)
    for ax, key, title in zip(axs,['raw','adjusted'],['(a) Total fusion gain','(b) Reduction of corruption gap']):
        for y, r in enumerate(gain_rows):
            point, low, high = r[key]
            full = r['suite']=='full40'
            ax.errorbar(point,y,xerr=[[point-low],[high-point]],fmt='o' if full else 's',
                        color='#176b87' if full else '#a34f20',capsize=3,markersize=5)
        ax.axvline(0,color='.5',lw=.8)
        ax.grid(axis='x',alpha=.2)
        ax.set_title(title,pad=12)
        ax.set_xlabel('AP50 difference (points)')
        ax.set_ylim(3.6,-.6)
    axs[0].set_yticks(range(4),['YOLO11n / 40','YOLO11n / 36','YOLO26n / 40','YOLO26n / 36'])
    axs[0].set_xlim(-.7,12.8)
    axs[1].set_xlim(-.3,5.1)
    save_fig(fig,'unified_paired_gains')

    natives = ['gm::paired','ica::paired','deformcat::paired']
    codes = [f'M{i:02d}' for i in range(1,15)]
    interaction = rows(run/'statistics/diagnostics/interaction_references.csv')
    selected = {(r['profile'],r['model']):r for r in interaction if int(r['severity'])==2 and r['model'] in natives}
    assert set(selected)=={(c,m) for c in codes for m in natives}
    matrix = np.array([[float(selected[c,m]['estimate']) for m in natives] for c in codes])
    # Recompute the entire matrix from the full-precision frozen AP tensor.
    from multifailbench.corruptions.engine import MultiFailCorruptionEngine
    from render_review_diagnostics import matched_interaction
    profiles = MultiFailCorruptionEngine().profiles
    for i,c in enumerate(codes):
        check = matched_interaction(values,conditions,profiles,c,2)['additive']
        for j,m in enumerate(natives):
            entry = selected[c,m]
            np.testing.assert_allclose([float(entry[k]) for k in ['estimate','low','high']],
                                      [check[0,models.index(m)],*np.percentile(check[1:,models.index(m)],[2.5,97.5])],atol=1e-10)
    labels = [c+'  '+ ' + '.join(profiles[c]['components']) for c in codes]
    fig, ax = plt.subplots(figsize=(7.1,6.3),layout='constrained')
    limit = float(np.ceil(abs(matrix).max()))
    im=ax.imshow(matrix,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_xticks(range(3),[label(m) for m in natives])
    ax.set_yticks(range(14),labels)
    ax.set_title('Matched compound contrast at severity 2',pad=12)
    for i in range(14):
        for j in range(3):
            ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center',fontsize=10,
                    color='white' if abs(matrix[i,j])>limit*.6 else '#161616')
    fig.colorbar(im,ax=ax,label='Additive AP50 contrast (points)',fraction=.045,pad=.04)
    save_fig(fig,'unified_interactions')
    minima = matrix.argmin(axis=0)
    data=[]
    for i,c in enumerate(codes):
        cells=[]
        for j,m in enumerate(natives):
            r=selected[c,m]
            point=f"{float(r['estimate']):.2f}"
            if i==minima[j]:point=r'\textbf{'+point+'}'
            cells.append(point+f" [{float(r['low']):.2f}, {float(r['high']):.2f}]")
        data.append([c,*cells])
    save_text('unified_interactions_table.tex', table(['Profile',*[label(m) for m in natives]],data))
    extrema = {m:dict(profile=codes[minima[j]],estimate=float(matrix[minima[j],j])) for j,m in enumerate(natives)}

    # Selector frequencies are bootstrap diagnostics, never calibrated choice probabilities.
    fig, ax = plt.subplots(figsize=(7.1,3.5),layout='constrained')
    pool_rows=[]
    for pool_key, pool_title, pool in [('primary_full_pool','All 13',list(range(13))),
                                     ('no_GM_pool','Without GM',[i for i,m in enumerate(models) if m!='gm::paired'])]:
        result=pool_comparison(validation,values,models,conditions,pool)
        for objective in ['clean','full']:
            counts={m:int(np.sum(result[objective+'_indices'][1:]==i)) for i,m in enumerate(models)}
            expected=diagnostics[pool_key][objective+'_counts']
            assert {m:n for m,n in counts.items() if n}==expected
            pool_rows.append((pool_title+' / '+objective,counts))
    left=np.zeros(4)
    for m,color in zip(natives,['#176b87','#d59632','#7061a5']):
        widths=np.array([r[1][m] for r in pool_rows])
        ax.barh(range(4),widths,left=left,label=label(m),color=color,height=.58)
        for i,w in enumerate(widths):
            if w>=55:ax.text(left[i]+w/2,i,str(w),ha='center',va='center',color='white',fontweight='bold',fontsize=10)
        left+=widths
    np.testing.assert_equal(left,[1000]*4)
    ax.set(yticks=range(4),yticklabels=[r[0] for r in pool_rows],xlim=(0,1000),
           xlabel='Selections among 1,000 frozen crossed draws',ylim=(3.6,-.6))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False,fontsize=9)
    save_fig(fig,'unified_selection')
    report=dict(status='DERIVED_FROM_VERIFIED_FROZEN_EVIDENCE',scope='Exploratory diagnostics; no new primary contrasts',
                source_manifests={k:sha(run/'statistics'/k/'manifest.json') for k in parents},
                source_tensor_sha256=sha(source), review_diagnostics_sha256=sha(paper/'review_diagnostics.json'),
                generator_sha256=sha(__file__), gains=gain_rows, native_severity2_minima=extrema,
                native_interactions_checked=42, text_geometry=geometry, outputs=outputs)
    (paper/'unified_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(outputs=len(outputs), minima=extrema, geometry=geometry),indent=2))

if __name__=='__main__':main()

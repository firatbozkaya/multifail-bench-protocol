"""Render the M3FD accuracy, inference-cost, and calibration tables."""
import argparse
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.uncertainty import profile_weights
from scripts.render_campaign_v2 import fmt, interval, label, read_closed, rows, table


def accuracy(campaign, timing):
    root = campaign/'statistics/main'
    read_closed(root, 698)
    models = rows(root/'model_summary.csv')
    details = {(r['model'], r['code'], int(r['severity'])): r for r in rows(root/'condition_results.csv')}
    with np.load(root/'hierarchical_arrays.npz', allow_pickle=False) as archive:
        identities = archive['models'].tolist()
        conditions = [(code, int(severity)) for code, severity in (v.split(':') for v in archive['conditions'])]
        compound = archive['test'][0] @ profile_weights(conditions, 'compound')
        macro_weights = profile_weights(conditions, 'all')
        macro = archive['test'][0] @ macro_weights
    if identities != [r['model'] for r in models] or not np.allclose(
            macro, [float(r['profile_macro_AP50']) for r in models], atol=1e-10, rtol=0):
        raise ValueError('Controlled point estimates disagree')
    timings = {}
    for method in ('gm', 'ica', 'deformcat', 'yolo'):
        receipt = json.loads((timing/f'{method}-timing.json').read_text())
        if receipt['batch_size'] != 1 or receipt['measured_pairs'] != 40 or receipt['warmup'] != 8:
            raise ValueError('Unexpected timing design')
        timings.update(receipt['results'])
    if set(timings) != set(identities):
        raise ValueError('The latency profiles must cover all configurations')
    data = []
    for index, row in enumerate(models):
        model = row['model']
        profile = timings[model]
        map95 = sum(w*float(details[model, code, severity]['mAP_50_95'])
                    for (code, severity), w in zip(conditions, macro_weights) if w > 0)
        data.append([label(model), fmt(row['clean_AP50']),
            interval(row['profile_macro_AP50'], row['macro_low'], row['macro_high']),
            fmt(compound[index]), fmt(row['worst_condition_AP50']), fmt(map95),
            fmt(profile['parameters']/1e6), fmt(profile['median_ms']), fmt(profile['p95_ms'])])
    return table(['Configuration','Clean','Macro [range]','Cmpd.','Min.','AP50:95',
                  'Params (M)','Median','95th pct.'], data, '@{}lrrrrrrrr@{}')


def calibration(summary):
    records = {(r['condition'], r['model']): r for r in rows(summary)}
    order = ['CLEAN', 'S01', 'T04', 'M12', 'S02', 'R07', 'M13']
    names = dict(zip(order, ['Clean', 'RGB loss', 'Thermal banding', 'RGB loss + banding',
                             'Thermal loss', 'RGB motion blur', 'Thermal loss + blur']))
    gm = [[names[code], *[fmt(records[code,'gm::paired'][k])
        for k in ('ece', 'mean_confidence', 'signed_gap', 'miss_at_025')]] for code in order]
    wbf = [[model.replace('yolo', 'YOLO'), code, *[fmt(records[code, model + '::' + rule][key])
           for key in ('ece','miss_at_025') for rule in ('late_wbf', 'late_wbf_valid')]]
           for model in ('yolo11n','yolo26n') for code in ('S01','S02','M12','M13')]
    return (
        r'''\begin{table}[!t]
\centering
\caption{GM-DETR calibration and misses. ECE and signed gap are percentage points. Confidence and misses are percentages. Binary dropout uses its only setting. Blur, banding, and their compounds use severity 2.}
\label{tab:calibration_main}
\setlength{\tabcolsep}{2.6pt}
'''+table(['Condition','ECE','Conf.','Gap','Miss at 0.25'],gm,'@{}lrrrr@{}')+r'''\end{table}

\begin{table}[!t]
\centering
\caption{WBF and WBF with availability flags. ECE is in percentage points. Miss is the percentage of targets missed at confidence 0.25.}
\label{tab:threshold_main}
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}llrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{ECE} & \multicolumn{2}{c}{Miss at 0.25} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Family & Profile & WBF & + flag & WBF & + flag \\
\midrule
'''+''.join(' & '.join(row)+r' \\'+'\n' for row in wbf)+r'''\bottomrule
\end{tabular}
\end{table}
''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('timing', type=Path)
    parser.add_argument('paper', type=Path)
    args = parser.parse_args()
    (args.paper/'m3fd-model-results.tex').write_text(accuracy(args.campaign, args.timing))
    (args.paper/'calibration-tables.tex').write_text(calibration(args.paper/'calibration_summary.csv'))


if __name__ == '__main__':
    main()

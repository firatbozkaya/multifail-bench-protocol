"""Deterministic, CPU-only post-hoc diagnostics from sealed controlled evidence.

Point row zero and bootstrap rows 1:1001 stay paired throughout; all new ranges
are pointwise percentiles. No primary estimand, inference or source is rewritten.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np

from multifailbench.campaign.diagnostics import load_closed_main, interaction_draws
from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import profile_weights
from multifailbench.corruptions.engine import MultiFailCorruptionEngine
from scripts.render_campaign_v2 import label, table

ROOT = Path(__file__).resolve().parents[1]
LOSS = {'S01', 'S02', 'M12', 'M13'}


def interval(values):
    values = np.asarray(values, float)
    low, high = np.quantile(values[1:], [.025, .975])
    return dict(estimate=float(values[0]), low=float(low), high=float(high))


def exclusion_weights(conditions, excluded):
    retained = [(i, code) for i, (code, _) in enumerate(conditions)
                if code != 'CLEAN' and code not in excluded]
    profiles = {code for _, code in retained}
    if not profiles:
        raise ValueError('Empty retained profile inventory')
    weights = np.zeros(len(conditions))
    counts = Counter(code for _, code in retained)
    for i, code in retained:
        weights[i] = 1 / len(profiles) / counts[code]
    return weights


def gain_above_clean(values, conditions, rgb, nms, excluded=frozenset()):
    difference = values[:, nms] - values[:, rgb]
    return difference @ exclusion_weights(conditions, excluded) - difference[:, conditions.index(('CLEAN', 0))]


def pool_comparison(validation, test, models, conditions, pool):
    if not pool or len(set(pool)) != len(pool) or any(i < 0 or i >= len(models) for i in pool):
        raise ValueError('Unique nonempty candidate pool required')
    ordered = np.asarray(sorted(pool, key=lambda i: models[i]))
    choose = lambda weights: ordered[np.argmax((validation @ weights)[:, ordered], axis=1)]
    clean = choose(profile_weights(conditions, 'clean'))
    full = choose(profile_weights(conditions, 'all'))
    target = test @ profile_weights(conditions, 'compound')
    oracle = target[:, pool].max(axis=1)
    rows = np.arange(len(target))
    clean_regret = oracle - target[rows, clean]
    full_regret = oracle - target[rows, full]
    return dict(clean_indices=clean, full_indices=full, clean_regret=clean_regret,
                full_regret=full_regret, delta=full_regret-clean_regret)


def matched_interaction(values, conditions, profiles, code='M01', severity=2):
    components = profiles[code]['components']
    keys = [('CLEAN', 0)] + [(c, 1 if profiles[c].get('binary_only') else severity) for c in components] + [(code, severity)]
    scores = [values[:, :, conditions.index(key)] for key in keys]
    additive, _ = interaction_draws(values, conditions, code, severity, profiles)
    return dict(components=components, clean=scores[0], single_a=scores[1], single_b=scores[2],
                compound=scores[3], additive=additive)


def validate_inputs(run):
    main = run/'statistics/main'
    data = load_closed_main(main)  # validates every main output hash and complete axes
    diagnostic = run/'statistics/diagnostics'
    state = json.loads((diagnostic/'manifest.json').read_text())
    if state.get('status') != 'COMPLETE' or state.get('n_boot') != 1000:
        raise ValueError('Complete exploratory parent required')
    if state['identity']['analysis_manifest_sha256'] != digest(main/'manifest.json'):
        raise ValueError('Diagnostic/main parent mismatch')
    inference = run/'inference/main/full/manifest.json'
    if digest(inference) != state['identity']['inference_manifest_sha256']:
        raise ValueError('Inference parent identity changed')
    if json.loads(inference.read_text())['status'] != 'COMPLETE':
        raise ValueError('Complete inference parent required')
    for name, sha in state['outputs'].items():
        if Path(name).name != name or digest(diagnostic/name) != sha:
            raise ValueError('Closed diagnostic payload changed: '+name)
    source_files = ['scripts/analyze_objective_sensitivity.py', 'multifailbench/campaign/diagnostics.py', 'multifailbench/campaign/uncertainty.py',
                    'multifailbench/corruptions/engine.py', 'configs/corruption_spec_v1.yaml']
    for name in source_files:
        if digest(ROOT/name) != state['identity']['source'][name]:
            raise ValueError('Measured diagnostic definition changed: '+name)
    inputs = [main/'manifest.json', main/'hierarchical_arrays.npz', main/'all_seed_realization_metrics.json',
              diagnostic/'manifest.json', diagnostic/'interaction_references.csv', inference]
    inputs += [ROOT/name for name in source_files]
    inputs += [Path(__file__), ROOT/'scripts/render_campaign_v2.py']
    return data, {os.path.relpath(p, ROOT): digest(p) for p in inputs}


def summarize_pool(result, models, pool):
    clean = result['clean_indices']; full = result['full_indices']
    return dict(pool=[models[i] for i in pool], delta=interval(result['delta']),
                clean_regret=interval(result['clean_regret']), full_regret=interval(result['full_regret']),
                point_clean=models[clean[0]], point_full=models[full[0]],
                bootstrap_switches=int(np.sum(clean[1:] != full[1:])),
                clean_counts=dict(Counter(models[i] for i in clean[1:])),
                full_counts=dict(Counter(models[i] for i in full[1:])))


def seed_arrays(rows, models, conditions):
    seeds = sorted({r['training_seed'] for r in rows})
    arrays = {}
    for split in ['val', 'test']:
        buckets = {}
        for r in rows:
            if r['split'] == split:
                key = (r['training_seed'], r['model'], r['code'], r['severity'])
                bucket = buckets.setdefault(key, {})
                replicate = r['corruption_replicate']
                if replicate in bucket:
                    raise ValueError('Duplicate seed/realization metric')
                bucket[replicate] = r['metrics']['mAP_50']
        values = np.empty((len(seeds), len(models), len(conditions)))
        for s, seed in enumerate(seeds):
            for m, model in enumerate(models):
                for c, (code, severity) in enumerate(conditions):
                    bucket = buckets[(seed, model, code, severity)]
                    if set(bucket) != ({0} if code == 'CLEAN' else {0, 1, 2}):
                        raise ValueError('Incomplete seed/realization metric inventory')
                    values[s, m, c] = np.mean(list(bucket.values()))
        arrays[split] = values
    return seeds, arrays


def derive(data, metric_rows, references):
    models = data['models']; conditions = data['conditions']
    test = data['test']; validation = data['validation']
    allpool = list(range(len(models))); gm = models.index('gm::paired')
    full = pool_comparison(validation, test, models, conditions, allpool)
    nogm = [i for i in allpool if i != gm]
    reduced = pool_comparison(validation, test, models, conditions, nogm)
    gains = []
    for family in ['yolo11n', 'yolo26n']:
        rgb = models.index(family+'::rgb'); nms = models.index(family+'::late_nms')
        for suite, excluded in [('full40', set()), ('without_complete_loss36', LOSS)]:
            gains.append(dict(family=family, suite=suite,
                              **interval(gain_above_clean(test, conditions, rgb, nms, excluded))))
    matched = matched_interaction(test, conditions, MultiFailCorruptionEngine().profiles)
    interactions = []
    selected = ['gm::paired', 'ica::paired', 'deformcat::paired', 'yolo11n::rgb', 'yolo11n::ir', 'yolo26n::rgb', 'yolo26n::ir']
    indexed = {(r['model'], r['profile'], int(r['severity'])): r for r in references}
    for model in selected:
        m = models.index(model)
        row = dict(model=model, **{key: interval(matched[key][:, m]) for key in ['clean', 'single_a', 'single_b', 'compound', 'additive']})
        reference = indexed[(model, 'M01', 2)]
        if any(not np.isclose(row['additive'][key], float(reference[key]), atol=1e-10, rtol=0) for key in ['estimate', 'low', 'high']):
            raise ValueError('M01 interaction does not reproduce sealed diagnostic')
        interactions.append(row)
    alternatives = [i for i in allpool if i != gm]
    margins = {}
    for protocol in ['clean', 'all']:
        scores = validation @ profile_weights(conditions, protocol)
        margins[protocol] = interval(scores[:, gm] - scores[:, alternatives].max(axis=1))
    switched = []
    for d in np.flatnonzero(full['clean_indices'][1:] != full['clean_indices'][0]) + 1:
        scores = validation[d] @ profile_weights(conditions, 'clean')
        winner = full['clean_indices'][d]
        switched.append(dict(bootstrap_draw=int(d), clean_selected=models[winner],
                             full_selected=models[full['full_indices'][d]],
                             selected_minus_GM_clean_validation=float(scores[winner]-scores[gm]),
                             delta=float(full['delta'][d]), clean_regret=float(full['clean_regret'][d]),
                             full_regret=float(full['full_regret'][d])))
    seeds, arrays = seed_arrays(metric_rows, models, conditions)
    if not np.allclose(arrays['test'].mean(axis=0), test[0], atol=1e-10, rtol=0):
        raise ValueError('Seed metrics fail to reproduce sealed test point')
    if not np.allclose(arrays['val'].mean(axis=0), validation[0], atol=1e-10, rtol=0):
        raise ValueError('Seed metrics fail to reproduce sealed validation point')
    per_seed = []
    for s, seed in enumerate(seeds):
        row = dict(training_seed=seed, gains=[], GM_margins={})
        for family in ['yolo11n', 'yolo26n']:
            rgb = models.index(family+'::rgb'); nms = models.index(family+'::late_nms')
            difference = arrays['test'][s, nms]-arrays['test'][s, rgb]
            for suite, excluded in [('full40', set()), ('without_complete_loss36', LOSS)]:
                raw = float(difference @ exclusion_weights(conditions, excluded))
                clean = float(difference[conditions.index(('CLEAN', 0))])
                row['gains'].append(dict(family=family, suite=suite, raw_gain=raw, clean_gain=clean, gain_above_clean=raw-clean))
        for split, values in arrays.items():
            row['GM_margins'][split] = {}
            for protocol in ['clean', 'all']:
                scores = values[s] @ profile_weights(conditions, protocol)
                competitor = min(alternatives, key=lambda i: (-scores[i], models[i]))
                row['GM_margins'][split][protocol] = dict(GM_minus_best_other=float(scores[gm]-scores[competitor]), best_other=models[competitor])
        per_seed.append(row)
    return dict(status='EXPLORATORY_POST_HOC', range_type='Pointwise 2.5/97.5 percentiles of 1000 paired frozen crossed draws; not simultaneous',
                units='AP50 percentage points', gain_above_clean=gains,
                primary_full_pool=summarize_pool(full, models, allpool), no_GM_pool=summarize_pool(reduced, models, nogm),
                no_GM_definition='GM omitted identically from validation selectors and compound-test oracle; lexicographic model-ID ties; selectors refit within every draw',
                interaction_definition='M01 severity 2: R01 severity 2 + T02 severity 2; additive = compound - single_R01 - single_T02 + clean; negative means below additive reference',
                interaction_components=matched['components'], matched_interactions=interactions,
                GM_validation_margins=margins, clean_selector_changed_draws=switched, per_seed=per_seed,
                limitations='Exploratory post-hoc diagnostics; finite three-seed uncertainty; selected epochs/training data conditioned on; profile weights are benchmark objectives, not exposure frequencies; negative controls are modality-specific descriptive checks')


def formatted(row):
    return f"{row['estimate']:.3f} [{row['low']:.3f}, {row['high']:.3f}]"


def render(result):
    compact = lambda r: f"{r['estimate']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
    interactions = [[label(r['model'])] + [f"{r[k]['estimate']:.2f}" for k in ['clean', 'single_a', 'single_b', 'compound']] + [compact(r['additive'])]
                    for r in result['matched_interactions']]
    interaction_tex = ('% Generated exploratory matched M01s2 diagnostic. All ranges pointwise.\n' +
        '{\\small\n\\setlength{\\tabcolsep}{2pt}\n' + table(['Model', 'Clean', 'R01s2', 'T02s2', 'M01s2', 'Additive excess'], interactions) + '}\n')
    gains = [[r['family'], '40' if r['suite']=='full40' else '36', formatted(r)] for r in result['gain_above_clean']]
    gains_tex = '% Generated exploratory corruption gain minus clean gain.\n' + table(['Family', 'Profiles', 'NMS--RGB excess gain'], gains)
    selection = [[name, r['point_clean'], r['point_full'], formatted(r['delta']), str(r['bootstrap_switches'])]
                 for name, r in [('Full 13', result['primary_full_pool']), ('Without GM', result['no_GM_pool'])]]
    # Candidate IDs contain underscores; escape for TeX.
    selection = [[v.replace('_', r'\_') for v in row] for row in selection]
    selection_tex = '% Full-pool row remains the original primary estimand; displayed ranges here are exploratory pointwise.\n' + table(['Pool', 'Clean selector', 'Full selector', '$R_{full}-R_{clean}$', 'Switch draws'], selection)
    seedrows = []
    marginrows = []
    for seed in result['per_seed']:
        for family in ['yolo11n', 'yolo26n']:
            cells = [r for r in seed['gains'] if r['family'] == family]
            seedrows.append([str(seed['training_seed']), family] + [f"{r['raw_gain']:.3f} / {r['gain_above_clean']:.3f}" for r in cells])
        marginrows.append([str(seed['training_seed'])] + [f"{seed['GM_margins'][split][protocol]['GM_minus_best_other']:.3f}"
                          for split in ['val', 'test'] for protocol in ['clean', 'all']])
    seed_tex = table(['Seed', 'Family', '40: raw / above clean', '36: raw / above clean'], seedrows)
    margin_tex = table(['Seed', 'Val. clean', 'Val. full', 'Test clean', 'Test full'], marginrows)
    supplement = (r"\section{Post-hoc paired and seed diagnostics}" + '\n'
        + r"\paragraph{Post-hoc paired diagnostics.} All ranges below are exploratory pointwise percentile ranges over the same 1,000 frozen crossed draws. Corruption gain minus clean gain is subtracted within each paired draw; the 36-profile inventory omits S01, S02, M12 and M13 and retains equal profile weights. These objectives do not represent field exposure frequencies." + '\n'
        + r"\begin{center}\footnotesize\input{review_diagnostics_gains.tex}\end{center}" + '\n'
        + r"The no-GM analysis removes GM identically from both validation selectors and the compound-test oracle, reselecting inside every draw with lexicographic model-ID ties. The original full-pool primary contrast is unchanged. This candidate-pool sensitivity supports no improvement claim." + '\n'
        + r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}\input{review_diagnostics_selection.tex}\end{center}" + '\n'
        + r"\paragraph{Three-seed descriptive decomposition.} Entries below give raw NMS--RGB corruption gain / gain minus clean gain. They are single-seed point estimates averaged over physical corruption realizations, with no per-seed inference." + '\n'
        + r"\begin{center}\footnotesize" + seed_tex + r"\end{center}" + '\n'
        + r"GM minus the strongest other candidate (AP50 points) is shown separately for each seed and split. Competitors may differ across cells; identities are retained in the generated JSON." + '\n'
        + r"\begin{center}\footnotesize" + margin_tex + r"\end{center}" + '\n'
        + f"The clean selector differs from its point-estimate identity in {len(result['clean_selector_changed_draws'])} of 1,000 draws. Draw IDs, winners, margins and regrets are retained in the generated JSON. These draws illustrate selector instability; they are not independent replications.\n")
    return dict(review_diagnostics_interaction_table=interaction_tex, review_diagnostics_gains=gains_tex,
                review_diagnostics_selection=selection_tex, review_diagnostics_supplement=supplement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'results/verified/benchmark-v2-20261109')
    parser.add_argument('--paper', type=Path, default=ROOT/'paper_archive')
    args = parser.parse_args()
    run = args.run.resolve(); paper = args.paper.resolve()
    data, inputs = validate_inputs(run)
    metrics = json.loads((run/'statistics/main/all_seed_realization_metrics.json').read_text())
    with (run/'statistics/diagnostics/interaction_references.csv').open() as stream:
        references = list(csv.DictReader(stream))
    result = derive(data, metrics, references)
    payload = paper/'review_diagnostics.json'
    payload.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    outputs = [payload]
    for stem, content in render(result).items():
        path = paper/(stem+'.tex'); path.write_text(content); outputs.append(path)
    receipt = dict(status='COMPLETE', scope='Exploratory post-hoc CPU-only; primary files untouched',
                   inputs=inputs, outputs={os.path.relpath(p, ROOT): digest(p) for p in outputs})
    (paper/'review_diagnostics_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    print(json.dumps(dict(gains=result['gain_above_clean'], no_GM=result['no_GM_pool'], switched=result['clean_selector_changed_draws']), indent=2))


if __name__ == '__main__':
    main()

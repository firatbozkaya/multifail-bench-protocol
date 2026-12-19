"""Paired analysis primitives. The caller supplies authenticated cluster membership.

Never manufacture scene scores or center an interval on a preferred result.
"""
import numpy as np

def appearance_only_scores(values):
    """Sensitivity pool excludes rules receiving hardware availability flags."""
    return {model: score for model, score in values.items() if not model.endswith('::late_wbf_valid')}

def interaction(clean, single_a, single_b, compound):
    values=np.asarray([clean,single_a,single_b,compound],float)
    if not np.isfinite(values).all():raise ValueError('Finite AP values required')
    return {'additive':float(compound-single_a-single_b+clean),
            'multiplicative':float(compound-single_a*single_b/clean) if clean>0 else None}

def selection_regret(development, test):
    if not development or development.keys()!=test.keys():raise ValueError('Identical nonempty model sets required')
    if not np.isfinite(list(development.values())+list(test.values())).all():raise ValueError('Finite scores required')
    selected=min(development,key=lambda m:(-development[m],m))
    oracle=min(test,key=lambda m:(-test[m],m))
    return {'selected':selected,'test_oracle':oracle,'test_regret':float(test[oracle]-test[selected]),'tie_rule':'lexicographic_model_id'}

def cluster_bootstrap(cluster_ids, statistic, n_boot=1000, seed=42, confidence=.95):
    """Re-evaluate a vector statistic on resampled image indices, jointly for all models.

    statistic(indices) must recompute dataset AP, NOT average precomputed per-scene AP.
    CIs condition on fixed checkpoints. Unknown true clustering remains a limitation.
    """
    if not cluster_ids or n_boot<2 or not 0<confidence<1:raise ValueError('Nonempty clusters, >=2 draws and valid confidence required')
    groups={}
    for i,g in enumerate(cluster_ids):groups.setdefault(g,[]).append(i)
    members=[np.array(v,int) for v in groups.values()]
    if len(members)<2:raise ValueError('At least two clusters required')
    rng=np.random.default_rng(seed)
    point=np.asarray(statistic(np.arange(len(cluster_ids))),float)
    rep=np.asarray([statistic(np.concatenate([members[j] for j in rng.integers(0,len(members),len(members))])) for _ in range(n_boot)],float)
    if not np.isfinite(point).all() or not np.isfinite(rep).all():raise ValueError('Undefined statistic in bootstrap; report/resolve unsupported categories explicitly')
    alpha=(1-confidence)/2
    return {'point':point,'low':np.quantile(rep,alpha,axis=0),'high':np.quantile(rep,1-alpha,axis=0),
            'replicates':rep,'n_clusters':len(members),'seed':seed}

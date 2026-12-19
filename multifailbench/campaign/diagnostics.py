"""Exploratory diagnostics on closed, paired controlled-campaign AP arrays."""
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import canonical_models, profile_weights
from multifailbench.corruptions.engine import MultiFailCorruptionEngine


def load_closed_main(root):
    root=Path(root)
    state=json.loads((root/'manifest.json').read_text())
    required=dict(status='COMPLETE',n_boot=1000,n_test_images=840,n_validation_images=420,
                  n_training_runs_per_configuration=3,source_shards=698)
    if any(state.get(k)!=v for k,v in required.items()) or len(set(state.get('completed',[])))!=698:
        raise ValueError('Complete controlled 698-shard/three-training-run analysis required')
    if 'hierarchical_arrays.npz' not in state['outputs']:raise ValueError('Missing closed score arrays')
    for name,sha in state['outputs'].items():
        if Path(name).name!=name or digest(root/name)!=sha:raise ValueError('Closed analysis payload changed')
    with np.load(root/'hierarchical_arrays.npz',allow_pickle=False) as data:
        result={k:data[k] for k in ['test','validation','models','conditions']}
    expected=MultiFailCorruptionEngine().list_all_conditions()
    if result['models'].tolist()!=canonical_models() or result['conditions'].tolist()!=[f'{c}:{s}' for c,s in expected]:
        raise ValueError('Controlled model/condition order changed')
    if any(result[k].shape!=(1001,13,117) or not np.isfinite(result[k]).all() or
           np.any(result[k]<-1e-8) or np.any(result[k]>100+1e-8) for k in ['test','validation']):
        raise ValueError('Complete finite paired crossed score axes required')
    result['models']=result['models'].tolist();result['conditions']=expected
    return result


def selection_draws(validation,test,models,conditions,protocol,pool):
    validation=np.asarray(validation,float);test=np.asarray(test,float)
    if (validation.shape!=test.shape or validation.ndim!=3 or
        validation.shape[1:]!=(len(models),len(conditions)) or not pool or
        len(set(pool))!=len(pool) or any(i<0 or i>=len(models) for i in pool) or
        not np.isfinite(validation).all() or not np.isfinite(test).all()):
        raise ValueError('Matched finite validation/test arrays and unique candidate pool required')
    scores=validation@profile_weights(conditions,protocol)
    target=test@profile_weights(conditions,'compound')
    ordered=sorted(pool,key=lambda i:models[i])
    chosen=np.asarray(ordered)[np.argmax(scores[:,ordered],axis=1)]
    regret=target[:,pool].max(axis=1)-target[np.arange(len(target)),chosen]
    return np.asarray(models)[chosen],regret


def interaction_draws(values,conditions,code,severity,profiles):
    from scripts.analyze_objective_sensitivity import reference_contrasts
    a,b=profiles[code]['components']
    sa=1 if profiles[a].get('binary_only') else severity
    sb=1 if profiles[b].get('binary_only') else severity
    keys=[('CLEAN',0),(a,sa),(b,sb),(code,severity)]
    return reference_contrasts(*[values[:,:,conditions.index(k)] for k in keys])

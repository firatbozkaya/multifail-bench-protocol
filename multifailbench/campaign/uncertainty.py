"""Crossed training/group/corruption resampling for the controlled cohort.

These are approximate finite-seed bootstrap ranges. Epoch selection and the
training data distribution are conditioned on, rather than retrained per draw.
"""
import numpy as np


def canonical_models():
    return sorted([f'{family}::{rule}' for family in ['yolo11n','yolo26n']
                   for rule in ['rgb','ir','late_nms','late_wbf','late_wbf_valid']]+
                  [method+'::paired' for method in ['gm','ica','deformcat']])


def validate_analysis_inventory(models,conditions):
    from multifailbench.corruptions.engine import MultiFailCorruptionEngine
    expected=MultiFailCorruptionEngine().list_all_conditions()
    if len(models)!=13 or set(models)!=set(canonical_models()):raise ValueError('Incomplete frozen13-model pool')
    if len(conditions)!=117 or set(conditions)!=set(expected):raise ValueError('Incomplete frozen117-condition inventory')


def crossed_draws(validation_groups,test_groups,n_boot=1000,seed=42):
    if n_boot<2:raise ValueError('At least two bootstrap draws required')
    rng=np.random.default_rng(seed)
    result=dict(training=rng.integers(0,3,size=(n_boot,3)),corruption=rng.integers(0,3,size=(n_boot,3)))
    for name,groups in [('validation',validation_groups),('test',test_groups)]:
        if len(groups)<2 or any(not len(g) for g in groups):raise ValueError('At least two nonempty groups required')
        flat=[i for group in groups for i in group]
        if sorted(flat)!=list(range(len(flat))):raise ValueError('Groups must partition local image indices')
        members=[np.asarray(g,dtype=np.int64) for g in groups]
        result[name]=[np.concatenate([members[j] for j in rng.integers(0,len(groups),len(groups))]) for _ in range(n_boot)]
    return result


def axis_average(values,training_draw,corruption_draw):
    values=np.asarray(values,dtype=float)
    if values.ndim!=4 or values.shape[1:3]!=(3,3) or not np.isfinite(values).all():
        raise ValueError('Finite model x three training x three corruption x condition scores required')
    train=np.asarray(training_draw);corrupt=np.asarray(corruption_draw)
    if train.shape!=(3,) or corrupt.shape!=(3,) or np.any(train<0) or np.any(train>2) or np.any(corrupt<0) or np.any(corrupt>2):
        raise ValueError('Exactly three draws from each separate crossed axis required')
    return values[:,train][:,:,corrupt].mean(axis=(1,2))


def combine_realizations(realizations,corruption_draws,clean=False):
    if set(realizations)!=(set([0]) if clean else set([0,1,2])):
        raise ValueError('Incomplete physical corruption realization inventory')
    if clean:return realizations[0]['point'],realizations[0]['bootstrap']
    draws=np.asarray(corruption_draws)
    point=np.mean([realizations[r]['point'] for r in range(3)],axis=0)
    bootstrap=sum(realizations[r]['bootstrap']*(draws==r).mean(axis=1)[:,None] for r in range(3))
    if not np.isfinite(point).all() or not np.isfinite(bootstrap).all():raise ValueError('Undefined corruption aggregate')
    return point,bootstrap


def profile_weights(conditions,kind):
    if kind not in ['clean','all','compound','base','base8']:raise ValueError('Unknown profile inventory')
    base8={'R01','R06','T02','T04','S01','S02','S05','S06'}
    allowed=[(i,c) for i,(c,_) in enumerate(conditions) if
        (c=='CLEAN' if kind=='clean' else c!='CLEAN' and
         (kind=='all' or kind=='compound' and c.startswith('M') or
          kind=='base' and not c.startswith('M') or kind=='base8' and c in base8))]
    if not allowed:raise ValueError('Empty profile inventory')
    profiles={c for i,c in allowed};weights=np.zeros(len(conditions))
    for i,code in allowed:weights[i]=1/len(profiles)/sum(c==code for j,c in allowed)
    return weights


def primary_statistics(test,validation,models,conditions):
    test=np.asarray(test,dtype=float);validation=np.asarray(validation,dtype=float)
    if test.shape!=validation.shape or test.shape!=(len(models),len(conditions)) or len(set(models))!=len(models):
        raise ValueError('Matched unique model/condition scores required')
    if not np.isfinite(test).all() or not np.isfinite(validation).all():raise ValueError('Undefined primary score')
    robust=test@profile_weights(conditions,'all');compound=test@profile_weights(conditions,'compound')
    clean_val=validation@profile_weights(conditions,'clean');full_val=validation@profile_weights(conditions,'all')
    choose=lambda scores:min(range(len(models)),key=lambda i:(-scores[i],models[i]))
    clean=choose(clean_val);full=choose(full_val);contrasts=[]
    for family in ['yolo11n','yolo26n']:
        contrasts.append(robust[models.index(family+'::late_nms')]-robust[models.index(family+'::rgb')])
    contrasts.append(compound[clean]-compound[full]) # full regret minus clean regret; lower favors full.
    oracle=float(compound.max())
    return dict(contrasts=np.asarray(contrasts),clean_selected=models[clean],full_selected=models[full],
                clean_regret=oracle-float(compound[clean]),full_regret=oracle-float(compound[full]),
                macro_AP50=robust,compound_AP50=compound,
                tie_rule='lexicographic model ID',third_contrast='full40 minus clean-only compound-test regret')


def max_standardized_ranges(point,replicates,confidence=.95):
    if np.shape(point)!=(3,):
        raise ValueError('Exactly three prespecified contrasts required')
    return simultaneous_bootstrap_ranges(point, replicates, confidence)


def simultaneous_bootstrap_ranges(point, replicates, confidence=.95):
    """Max-standardized ranges for a fixed family of paired contrasts."""
    point=np.asarray(point,float);replicates=np.asarray(replicates,float)
    if point.ndim!=1 or not point.size or replicates.ndim!=2 or replicates.shape[1]!=len(point) or len(replicates)<2 or not 0<confidence<1:
        raise ValueError('A fixed nonempty contrast family and at least two draws are required')
    if not np.isfinite(point).all() or not np.isfinite(replicates).all():raise ValueError('Undefined simultaneous range')
    scale=replicates.std(axis=0,ddof=1);zero=scale==0
    if np.any(np.abs(replicates[:,zero]-point[zero])>1e-12):raise ValueError('Zero bootstrap variance away from point estimate')
    standardized=np.zeros_like(replicates)
    standardized[:,~zero]=np.abs(replicates[:,~zero]-point[~zero])/scale[~zero]
    critical=float(np.quantile(standardized.max(axis=1),confidence))
    return dict(low=point-critical*scale,high=point+critical*scale,standard_error=scale,critical=critical,
                zero_empirical_variance=np.flatnonzero(zero).tolist(),
                caveat='Approximate simultaneous max-standardized bootstrap ranges; only three training seeds; selection/ties nonregular; zero empirical variance is not certainty')

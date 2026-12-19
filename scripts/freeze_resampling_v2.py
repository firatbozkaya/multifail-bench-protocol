"""Freeze all1000 crossed resampling draws before inspecting new AP results."""
import argparse
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.tasks import digest
from multifailbench.campaign.uncertainty import crossed_draws,canonical_models,validate_analysis_inventory
from multifailbench.corruptions.engine import MultiFailCorruptionEngine


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--support',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);support=json.loads(args.support.read_text())
    groups={};class_presence={}
    for split in ['val','test']:
        ids=support['splits'][split];positions={iid:i for i,iid in enumerate(ids)}
        groups[split]=[[positions[iid] for iid in group] for group in support['components'][split]]
        class_presence[split]=np.array([[c in support['labels_by_id'][iid] for c in range(6)] for iid in ids])
    draws=crossed_draws(groups['val'],groups['test'],n_boot=1000,seed=20261109)
    arrays={k:draws[k] for k in ['training','corruption']};coverage={}
    for split,key in [('val','validation'),('test','test')]:
        samples=draws[key];counts=np.array([class_presence[split][indices].sum(axis=0) for indices in samples])
        # Do not redraw, omit a class, or invent zero AP. Stop with the actual
        # unsupported draw inventory if the frozen bootstrap changes classes.
        missing=np.argwhere(counts==0).tolist()
        coverage[split]=dict(groups=len(groups[split]),minimum_images_per_class_across_draws=counts.min(axis=0).tolist(),
                             missing_draw_class_pairs=missing)
        if missing:
            (args.out/'unsupported_class_draws.json').write_text(json.dumps(coverage,indent=2)+'\n')
            raise ValueError('Absent classes in frozen bootstrap draws; no silent retry or changed macro denominator')
        arrays[key+'_offsets']=np.r_[0,np.cumsum([len(v) for v in samples])]
        arrays[key+'_indices']=np.concatenate(samples)
    target=args.out/'draws.npz';np.savez_compressed(target,**arrays)
    models=canonical_models();conditions=MultiFailCorruptionEngine().list_all_conditions()
    validate_analysis_inventory(models,conditions)
    manifest=dict(status='FROZEN_RESAMPLING_DRAWS',support_sha256=digest(args.support),draws_sha256=digest(target),
        seed=20261109,n_boot=1000,models=models,conditions=conditions,training_seeds=[42,43,44],corruption_replicates=[0,1,2],
        class_support=coverage,method='Paired crossed seed/corruption draws, independent validation/test proxy-group draws',
        class_policy='Every frozen draw retains all six classes; fail closed if any do not; no redraw or class dropping',
        primary_contrasts=['YOLO11n NMS minus RGB profile-macro AP50','YOLO26n NMS minus RGB profile-macro AP50',
                           'full40 minus clean-only validation-selection compound-test regret'],
        caveat='Approximate max-standardized ranges, not replicate-studentized max-t; fixed selected epochs/training cohort;3trainingseeds; nonregular selection and unknown true scene independence')
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status=manifest['status'],class_support=coverage,draws_sha256=manifest['draws_sha256']),indent=2))


if __name__=='__main__':main()

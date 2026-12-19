"""Pre-results conditional resampling for fixed external checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from multifailbench.campaign.tasks import digest
from multifailbench.corruptions.engine import MultiFailCorruptionEngine


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    support_path=args.inputs/'support.json';support=json.loads(support_path.read_text());dataset=support['dataset']
    if dataset not in ['KAIST','LLVIP']:raise ValueError('Only the two admitted external datasets')
    receipt_path=args.inputs/'receipt.json';receipt=json.loads(receipt_path.read_text())
    if receipt['support_sha256']!=digest(support_path):raise ValueError('External support identity changed')
    args.out.mkdir(parents=True,exist_ok=False);ids=support['splits']['test'];positions={iid:i for i,iid in enumerate(ids)}
    if 'group_by_id' in support:
        grouped={}
        for iid in ids:grouped.setdefault(support['group_by_id'][iid],[]).append(positions[iid])
        groups=[grouped[k] for k in sorted(grouped)]
    else:groups=[[positions[i] for i in g] for g in support['components']['test']]
    def positive(iid):
        item=receipt['sources'][iid]['labels'];content=Path(item['path']).read_bytes()
        if hashlib.sha256(content).hexdigest()!=item['sha256']:raise ValueError('External target bytes changed')
        return bool(content.strip())
    with ThreadPoolExecutor(max_workers=16) as pool:presence=np.array(list(pool.map(positive,ids)),bool)
    seed={'KAIST':202611101,'LLVIP':202611102}[dataset];rng=np.random.default_rng(seed)
    corruption=rng.integers(0,3,size=(1000,3));samples=[];missing=[]
    for draw in range(1000):
        indices=np.concatenate([np.asarray(groups[g],int) for g in rng.integers(0,len(groups),len(groups))])
        if not presence[indices].any():missing.append(draw)
        samples.append(indices)
    if missing:
        (args.out/'unsupported_draws.json').write_text(json.dumps(missing));raise ValueError('Frozen external draw omits all positive GT; no redraw or invented zero AP')
    arrays=args.out/'draws.npz';np.savez_compressed(arrays,training=np.zeros((1000,1),int),corruption=corruption,
        test_offsets=np.r_[0,np.cumsum([len(v) for v in samples])],test_indices=np.concatenate(samples))
    models=['deformcat-published::paired::published']
    if dataset=='KAIST':models += [f'yolo11n::{rule}::s42' for rule in ['rgb','ir','late_nms','late_wbf','late_wbf_valid']]
    else:models += ['yolo11n::rgb::historical']
    manifest=dict(status='FROZEN_FIXED_CHECKPOINT_DRAWS',dataset=dataset,n_boot=1000,seed=seed,
        support_sha256=digest(support_path),input_receipt_sha256=digest(receipt_path),draws_sha256=digest(arrays),
        models=sorted(models),conditions=MultiFailCorruptionEngine().list_all_conditions(),
        n_images=len(ids),n_groups=len(groups),grouping=support['grouping'],missing_positive_draws=missing,
        minimum_positive_images=min(int(presence[index].sum()) for index in samples),
        conditioning='Fixed checkpoints: resample image groups and corruption realizations only; no training-seed variance estimated',
        caveat='Exploratory pointwise bootstrap; KAIST16sequence groups are limited; LLVIP visual groups are proxies; published exposure/selection ledger unavailable')
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('FROZEN_EXTERNAL_DRAWS',dataset,'images',len(ids),'groups',len(groups),'min_positive',manifest['minimum_positive_images'],flush=True)


if __name__=='__main__':main()

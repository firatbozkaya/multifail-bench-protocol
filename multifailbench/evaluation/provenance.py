"""Content checks shared by prediction-backed reporting, independent of model libraries."""
import hashlib
import json
from pathlib import Path

def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def checked_records(path, metric, image_ids, reference=None, audited_images=None):
    if file_digest(path)!=metric['predictions_sha256']:raise ValueError('Prediction hash mismatch')
    records=[json.loads(line) for line in Path(path).read_text().splitlines()]
    if [r['image_id'] for r in records]!=image_ids:raise ValueError('Prediction IDs/order mismatch')
    for record in records:
        iid=record['image_id']
        identity=json.dumps({'gt':record['gt'],'inputs':record['input_sha256']},sort_keys=True,allow_nan=False)
        if reference is not None:
            if iid in reference and reference[iid]!=identity:raise ValueError('Annotations or source inputs changed across models/conditions')
            reference[iid]=identity
        if audited_images is not None:
            for source,modality in [('rgb','vis'),('thermal','ir')]:
                if record['input_sha256'][source]!=audited_images[(iid,modality)]:raise ValueError('Image differs from proximity audit')
    return records

def json_safe(value):
    """Undefined detection metrics are null, never fabricated finite values."""
    import math
    try:
        import numpy as np
        if isinstance(value, np.ndarray):return [json_safe(v) for v in value.tolist()]
        if isinstance(value, (np.generic, np.number)):return value.item()
    except ImportError:
        pass
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

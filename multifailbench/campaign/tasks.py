"""Fail-closed task identity and completion contracts for the new campaign."""
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def task_fingerprint(task):
    scientific={k:v for k,v in task.items() if k not in ['estimated_seconds','priority']}
    return hashlib.sha256(json.dumps(scientific,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def claim_task_directory(task,directory):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    identity=directory/'task-identity.json'
    expected=task_fingerprint(task)
    if identity.exists():
        if json.loads(identity.read_text()).get('fingerprint')!=expected:
            raise ValueError('Incomplete task directory identity changed')
    else:
        if any(directory.iterdir()):raise ValueError('Existing task directory has no bound identity')
        identity.write_text(json.dumps(dict(fingerprint=expected))+'\n')


def validate_seals(manifest):
    for name,status in [('budget','COST_GATE_PASSED'),('admission','CORE_TRAINING_ADMITTED')]:
        evidence=manifest[name]
        if digest(evidence['path'])!=evidence['sha256']:raise ValueError('Campaign seal identity changed: '+name)
        record=json.loads(Path(evidence['path']).read_text())
        if record['status']!=status:raise ValueError('Campaign gate not passed: '+name)
        if name=='budget' and not record['decision']['allowed']:raise ValueError('Cost gate refused execution')
    for item in manifest['source_checks']:
        if digest(item['path'])!=item['sha256']:raise ValueError('Source/input identity changed: '+item['path'])
    for path in manifest.get('input_receipts',[]):
        receipt=json.loads(Path(path).read_text())
        if receipt['status']!='HASHED_CONTROLLED_TRAINING_INPUTS':raise ValueError('Unsealed training inputs')
        for sources in receipt['sources'].values():
            for item in sources.values():
                if digest(item['path'])!=item['sha256']:raise ValueError('Raw training input changed: '+item['path'])


def validate_completion(task,directory):
    directory=Path(directory).resolve()
    receipt=json.loads((directory/'receipt.json').read_text())
    if receipt.get('status')!='COMPLETE' or receipt.get('task_fingerprint')!=task_fingerprint(task):
        raise ValueError('Task completion identity mismatch: '+task['id'])
    outputs=receipt.get('outputs',{})
    if not outputs:raise ValueError('Task completion has no bound output')
    for relative,expected in outputs.items():
        p=(directory/relative).resolve()
        if not p.is_relative_to(directory) or not p.is_file() or digest(p)!=expected:
            raise ValueError('Task output identity mismatch: '+relative)
    return receipt


def validate_tasks(tasks):
    identifiers=set()
    for task in tasks:
        identity=task.get('id','')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',identity) or identity in ['.','..'] or identity in identifiers:
            raise ValueError('Invalid or duplicate task identity')
        identifiers.add(identity)
        command=task.get('command')
        if not isinstance(command,list) or not command or not all(isinstance(s,str) and s for s in command):
            raise ValueError('Task command must be a nonempty argument vector')
        task_fingerprint(task)
    for task in tasks:
        if set(task.get('depends_on',[]))-identifiers:raise ValueError('Missing task dependency')
    resolved=set()
    while len(resolved)<len(tasks):
        ready={t['id'] for t in tasks if set(t.get('depends_on',[]))<=resolved}-resolved
        if not ready:raise ValueError('Task dependency cycle')
        resolved.update(ready)
    return tasks

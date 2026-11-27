"""Single-GPU serial, bounded training/evaluation queue with durable status."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True)
    a=p.parse_args()
    gate=json.loads((a.root/'core_smoke/results.json').read_text())
    passed={r['method'] for r in gate if r['status']=='VERIFIED'}
    status_path=a.root/'queue.json'
    if status_path.exists():raise FileExistsError(status_path)
    status=dict(status='RUNNING',pid=os.getpid(),started=time.time(),methods=[],
                budget='four sequential models; each <=10000 updates or1800 training-loop seconds',
                source_sha256=digest(__file__))
    def persist():
        temp=status_path.with_suffix('.tmp');temp.write_text(json.dumps(status,indent=2));temp.replace(status_path)
    def execute(command,log):
        with log.open('x') as stream:
            return subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
    persist()
    for method in ('mip','flow','psd','mf'):
        row=dict(method=method,status='TRAINING',started=time.time(),evaluations=[])
        status['methods'].append(row);persist()
        if method not in passed:
            row.update(status='BLOCKED',reason='real-data core gate failed');persist();continue
        output=a.root/method
        command=[sys.executable,'-u','-m','reproductions.train.train_flow_family','--method',method,
                 '--upstream',str(a.upstream),'--archive',str(a.archive),'--teacher',str(a.teacher),
                 '--output',str(output),'--steps','10000','--max-seconds','1800']
        row['train_command']=command;persist()
        code=execute(command,a.root/(method+'_train.log'))
        if code:
            row.update(status='FAILED',train_exit_code=code,ended=time.time());persist();continue
        try:
            manifest=json.loads((output/'manifest.json').read_text())
            if manifest['actual_updates']<100 or not (output/'best.pt').is_file():
                raise ValueError('No validated checkpoint within the budget')
        except Exception as error:
            row.update(status='FAILED',reason=repr(error),ended=time.time());persist();continue
        row.update(status='EVALUATING',actual_updates=manifest['actual_updates'],
                   training_seconds=manifest['training_seconds'],best_sha256=digest(output/'best.pt'))
        persist()
        calls={'mip':[2],'flow':[10,2],'psd':[1,2],'mf':[1,2]}[method]
        for index,nfe in enumerate(calls):
            evaluation=a.root/(method+'_c8_nfe'+str(nfe))
            command=[sys.executable,'-u','-m','reproductions.acceleration_methods.evaluate_roster',
                     '--model','family','--upstream',str(a.upstream),'--checkpoint',str(output/'best.pt'),
                     '--output',str(evaluation),'--nfe',str(nfe),'--chunk','8']
            if index==0:command.append('--media')
            code=execute(command,a.root/(method+'_eval_nfe'+str(nfe)+'.log'))
            row['evaluations'].append(dict(nfe=nfe,exit_code=code,output=str(evaluation),command=command))
            persist()
        backup=Path.home()/'storage/frpb_model_backups_20261126/sweep_20261126b'/method/'best.pt'
        try:
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():shutil.copy2(output/'best.pt',backup)
            if digest(backup)!=row['best_sha256']:raise ValueError('Backup checksum mismatch')
            row['backup']=dict(path=str(backup),sha256=row['best_sha256'],status='VERIFIED')
        except Exception as error:
            row['backup']=dict(status='FAILED',error=repr(error))
        row.update(status='COMPLETE' if all(r['exit_code']==0 for r in row['evaluations']) else 'PARTIAL',ended=time.time())
        persist()
    status.update(status='QUEUE_COMPLETE',ended=time.time());persist()
    print(json.dumps(status,indent=2),flush=True)


if __name__=='__main__':main()

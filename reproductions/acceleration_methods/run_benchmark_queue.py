"""Fresh baseline media then preregistered paired independent evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root
    status_path=root/'benchmark_queue.json'
    if status_path.exists():raise FileExistsError(status_path)
    queue=json.loads((root/'queue.json').read_text())
    if queue['status']!='QUEUE_COMPLETE':raise ValueError('Do not overlap training timing')
    teacher=Path('checkpoints/cps_repro/pusht-train0-ema.ckpt')
    family=Path('third_party/mip_20261126')
    step_root=Path.home()/'storage2/projects/step_official_20261123'
    step=Path('runs/next_optimization/step_resume_3000_20261123a/step_3000.pt')
    entries=[('dp','dp',8,100),('new12','new12',2,None),('fast20_c8','fast',8,20),
             ('fast20_c2','fast',2,20),('step4_3000','step',2,4),('rti','rti',1,None),
             ('mip3k','mip3k',8,2)]
    status=dict(status='RUNNING',started=time.time(),jobs=[])
    def persist():status_path.write_text(json.dumps(status,indent=2))
    def evaluate(label,model,chunk,nfe,output,seed=13600000,media=False):
        checkpoint=Path('runs/acceleration_methods/mip/mip_c8_20261126a/best.pt') if model=='mip3k' else teacher
        upstream=step_root if model=='step' else family
        if model=='family':checkpoint=root/'flow/best.pt'
        command=[sys.executable,'-u','-m','reproductions.acceleration_methods.evaluate_roster',
                 '--model',model,'--checkpoint',str(checkpoint),'--upstream',str(upstream),
                 '--output',str(output),'--chunk',str(chunk),'--seed-start',str(seed)]
        if model=='step':command+=['--student',str(step)]
        if nfe is not None:command+=['--nfe',str(nfe)]
        if media:command.append('--media')
        item=dict(label=label,output=str(output),seed_start=seed,status='RUNNING',command=command)
        status['jobs'].append(item);persist()
        output.parent.mkdir(parents=True,exist_ok=True)
        with (root/(label+'.log')).open('x') as stream:
            code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
        item.update(status='COMPLETE' if code==0 else 'FAILED',exit_code=code);persist()
    for name,model,chunk,nfe in entries:
        evaluate('baseline_'+name,model,chunk,nfe,root/'baselines'/name,media=True)
    selection=json.loads((root/'flow_c8_nfe10/statistics/summary.json').read_text())
    if selection['success_count']<4 or selection['mean_score']<.90:
        status.update(status='COMPLETE_NO_INDEPENDENT_GATE',ended=time.time());persist();return
    registered=json.loads((root/'independent_preregistration.json').read_text())
    if registered['flow_checkpoint_sha256']!=digest(root/'flow/best.pt'):
        raise ValueError('Candidate changed after preregistration')
    for name,model,chunk,nfe in [('dp','dp',8,100),('fast20_c8','fast',8,20),
                               ('flow10_c8','family',8,10),('new12','new12',2,None)]:
        for group,seed in enumerate(registered['group_seed_starts']):
            evaluate('independent_'+name+'_'+str(group),model,chunk,nfe,
                     root/'independent'/name/str(group),seed,media=(group==0))
    status.update(status='COMPLETE',ended=time.time());persist()


if __name__=='__main__':main()

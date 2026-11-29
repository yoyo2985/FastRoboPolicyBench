"""Matched backend and grid ablation; parent must grant the single GPU first."""
import argparse,json,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--source-training',type=Path,default=Path('runs/phase2_optimization/c_training_20261128b'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    jobs=[];teacher='checkpoints/cps_repro/pusht-train0-ema.ckpt'
    for stage,name in [(10,'distill_pilot'),(5,'distill5_pilot')]:
        student=a.source_training/name/'best.pt'
        if not student.exists():jobs.append(dict(stage=stage,status='NOT_AVAILABLE_NO_STUDENT_CHECKPOINT'));continue
        for variant in ('student','original_grid_reference'):
            output=a.output/(variant+str(stage))
            if variant=='student':argv=[sys.executable,'-u','-m','reproductions.phase2_optimization.runner','--policy','distilled','--student',str(student),'--checkpoint',teacher,'--nfe',str(stage),'--episodes','20','--seed-start','28112800','--inference-seed','42','--precision','fp32']
            else:argv=[sys.executable,'-u','-m','reproductions.phase2_optimization.grid_reference_eval','--checkpoint',teacher,'--grid-checkpoint',str(student),'--episodes','20','--seed-start','28112800','--inference-seed','42']
            argv+=['--output',str(output)]
            with (a.output/(variant+str(stage)+'.log')).open('x',encoding='utf-8') as log:proc=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT)
            jobs.append(dict(stage=stage,variant=variant,returncode=proc.returncode,command=argv,status='PROCESS_DONE_REQUIRES_RESULT_VERIFICATION' if proc.returncode==0 else 'FAILED'))
            (a.output/'jobs.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
    (a.output/'jobs.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')

if __name__=='__main__':main()

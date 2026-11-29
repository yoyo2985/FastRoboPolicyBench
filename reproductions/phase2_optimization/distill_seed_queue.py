"""Development-only training-seed replication; deployment selection remains seed42."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def aggregate(root,prefix):
    summaries=[read(root/(prefix+'_'+str(seed))/'statistics/summary.json') for seed in (28112800,28112810)]
    if any(s.get('status')!='DONE' or s.get('episodes')!=10 or s.get('inference_seed')!=42 for s in summaries):
        raise ValueError('Expected two complete registered development batches')
    if [s['seed_start'] for s in summaries]!=[28112800,28112810]:raise ValueError('Unexpected development scenes')
    return dict(episodes=20,successes=sum(s['success_count'] for s in summaries),mean_score=sum(s['mean_score'] for s in summaries)/2)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-training',type=Path,default=Path('runs/phase2_optimization/c_training_20261128b'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--training-budget-seconds',type=float,default=10800)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    original=read(a.source_training/'training_costs.json')
    if not (a.source_training/'results.json').exists():raise ValueError('Original training queue must have finished first')
    initial=float(original['training_seconds']);used=0.;jobs=[];results={}
    selection=dict(selected_training_seed=42,replication_seeds=[123,2027],scope='DEVELOPMENT_ONLY',selection_rule='Never select a replication seed using these results or future test data')
    def save():
        (a.output/'training_costs.json').write_text(json.dumps(dict(prior_training_seconds=initial,new_training_seconds=used,total_training_seconds=initial+used,budget_seconds=a.training_budget_seconds,jobs=jobs),indent=2),encoding='utf-8')
        (a.output/'results.json').write_text(json.dumps(dict(selection=selection,results=results),indent=2),encoding='utf-8')
    qualified=None
    for stage,prefix in [(5,'distill5_eval'),(10,'distill_eval')]:
        try:gate=aggregate(a.source_training,prefix)
        except (OSError,ValueError,KeyError) as exc:
            selection[f'seed42_distill{stage}_development']=dict(status='UNAVAILABLE',reason=str(exc));continue
        selection[f'seed42_distill{stage}_development']=gate
        if gate['successes']>=8 and gate['mean_score']>=.8 and qualified is None:qualified=stage
    if qualified is None:
        selection['status']='STOP_SEED42_QUALITY_GATE';save();return
    selection['selected_qualified_stage']=qualified
    selection['status']='REPLICATION_GATE_PASSED';save()
    teacher='checkpoints/cps_repro/pusht-train0-ema.ckpt';archive='datasets/cps_repro/pusht-official.zip'
    def execute(name,module,args,training=False):
        nonlocal used
        if training:
            remaining=a.training_budget_seconds-initial-used
            if remaining<60:
                jobs.append(dict(name=name,status='SKIPPED_REMAINING_TRAINING_BUDGET'));save();return None
            args=args+['--max-seconds',str(min(900,remaining))]
        output=a.output/name
        command=[sys.executable,'-u','-m',module]+list(map(str,args))+['--output',str(output)]
        start=time.perf_counter()
        with (a.output/(name+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        wall=time.perf_counter()-start;cost=0.
        if training:
            completion=output/'completion.json'
            cost=float(read(completion)['seconds']) if completion.exists() else wall
            used+=cost
        jobs.append(dict(name=name,command=command,status='DONE' if proc.returncode==0 else 'FAILED',returncode=proc.returncode,wall_seconds=wall,training_seconds=cost));save()
        return output if proc.returncode==0 else None
    def evaluate(seed,stage,checkpoint):
        prefix=f'seed{seed}_{stage}_eval'
        for env in (28112800,28112810):
            result=execute(prefix+'_'+str(env),'reproductions.phase2_optimization.distill_eval',['--checkpoint',teacher,'--student',checkpoint,'--seed-start',str(env)])
            if result is None:return None
        result=aggregate(a.output,prefix);results[prefix]=result;save();return result
    for seed in (123,2027):
        stage10=execute(f'seed{seed}_distill10','reproductions.phase2_optimization.distill',['--checkpoint',teacher,'--archive',archive,'--seed',str(seed),'--updates','1000'],True)
        if stage10 is None or not (stage10/'best.pt').exists():continue
        score=evaluate(seed,'distill10',stage10/'best.pt')
        if qualified==10:
            jobs.append(dict(name=f'seed{seed}_distill5',status='NOT_REQUESTED_ORIGINAL_STAGE5_NOT_QUALIFIED'));save();continue
        if score is None or score['successes']<7:
            jobs.append(dict(name=f'seed{seed}_distill5',status='STOP_STAGE10_DEVELOPMENT_GATE'));save();continue
        stage5=execute(f'seed{seed}_distill5','reproductions.phase2_optimization.distill',['--checkpoint',teacher,'--archive',archive,'--teacher-student',stage10/'best.pt','--seed',str(seed),'--updates','1000'],True)
        if stage5 is not None and (stage5/'best.pt').exists():evaluate(seed,'distill5',stage5/'best.pt')
    selection['status']='REPLICATION_ATTEMPTED_SEED42_SELECTION_UNCHANGED';save()

if __name__=='__main__':main()

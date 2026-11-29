"""Build budgets from actual B3 counters, deduplicating rounded fixed controls."""
import argparse,csv,json,shlex
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--b3',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run-root',required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False); selected=[];budgets=set();commands=[]
    for mode in ('state','earlyexit','disagreement'):
        candidates=[]
        for f in a.b3.glob(mode+'*/summary.json'):
            d=json.loads(f.read_text());candidates.append((d['success_count'],d['mean_score'],f))
        _,_,path=max(candidates);calls=list(csv.DictReader((path.parent/'calls.csv').open()));mean=sum(float(r['nfe']) for r in calls)/len(calls);budget=max(1,min(100,int(mean+.5)));budgets.add(budget)
        selected.append(dict(mode=mode,source=str(path),mean_actual_nfe=mean,fixed_nfe=budget,rounding_difference=budget-mean))
    prefix='"$PY" -u -m reproductions.phase2_optimization.runner --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --episodes 40 --seed-start 28112800'
    for n in sorted(budgets):commands.append(prefix+f' --nfe {n} --output {shlex.quote(a.run_root+"/B3_matched_nfe"+str(n))}')
    for c in (2,4,8):commands.append(prefix+f' --nfe 10 --chunk {c} --output {shlex.quote(a.run_root+"/B4_fixed_c"+str(c))}')
    for mode in ('state','plan','interrupt'):commands.append(prefix+f' --nfe 10 --mode fixed --chunk-mode {mode} --threshold .06 --output {shlex.quote(a.run_root+"/B4_only_chunk_"+mode)}')
    (a.output/'selection.json').write_text(json.dumps(selected,indent=2));(a.output/'queue.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\nexport PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0\n'+ '\n'.join(commands)+'\n')

if __name__=='__main__':main()

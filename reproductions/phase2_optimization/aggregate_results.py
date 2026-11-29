"""Count true full closed-loop runs, including direct phase2 runner layouts.
Truncated diagnostics, replay media, aggregate/analysis summaries are excluded.
"""
import argparse,csv,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent);p.add_argument('--output',type=Path);a=p.parse_args();root=a.root
 rows=[];excluded=[]
 for path in sorted(root.rglob('summary.json')):
  d=json.loads(path.read_text(encoding='utf-8-sig'))
  # Full evaluator requires sibling episodes.json and calls.csv, DONE and actual count.
  ep=path.parent/'episodes.json';calls=path.parent/'calls.csv'
  if 'media' in path.parts or d.get('status')!='DONE' or not ep.is_file() or not calls.is_file():
   excluded.append(str(path.relative_to(root)));continue
  episodes=json.loads(ep.read_text(encoding='utf-8-sig'))
  if not isinstance(episodes,list) or len(episodes)!=d.get('episodes'):raise ValueError('Episode count mismatch '+str(path))
  pairs=[r['seed'] for r in episodes]
  if len(set(pairs))!=len(pairs):raise ValueError('Duplicate seeds within run '+str(path))
  request=path.parent/'request.json';req=json.loads(request.read_text(encoding='utf-8-sig')) if request.exists() else {}
  rows.append(dict(source=str(path.relative_to(root)),method=d.get('method'),policy=req.get('policy'),mode=req.get('mode'),chunk_mode=req.get('chunk_mode'),precision=d.get('precision',req.get('precision','fp32')),graph=d.get('graph',False),batch=d.get('rollout_batch',req.get('batch')),episodes=len(episodes),successes=sum(bool(r['success']) for r in episodes),mean_score=d.get('mean_score'),seed_start=d.get('seed_start'),inference_seed=d.get('inference_seed'),chunk=d.get('action_chunk',d.get('chunk',req.get('chunk'))),nfe_per_decision=d.get('nfe_per_decision',req.get('nfe')),actual_nfe_total=d.get('nfe'),p95_batch_ms=d.get('prediction_ms_all_calls',{}).get('p95'),model_ms_per_control=d.get('amortized_ms_per_executed_control'),wall_seconds=d.get('evaluation_wall_seconds'),weight_sha256=d.get('weight_sha256',d.get('checkpoint_sha256')),scope=d.get('scope')))
 out=a.output or root/'benchmark_metrics.csv'
 if rows:
  with out.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(dict(completed_runs=len(rows),completed_episodes=sum(r['episodes'] for r in rows),excluded_summary_files=len(excluded),scope='distinct completed full policy runs; not distinct environments; diagnostic branches excluded'),indent=2))
if __name__=='__main__':main()

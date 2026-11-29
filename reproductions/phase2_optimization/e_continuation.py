"""E bounded gated continuation, invoked only by parent's serial GPU scheduler."""
import argparse,json,subprocess,sys,csv
from pathlib import Path
import numpy as np

def run(module,*argv):subprocess.run([sys.executable,'-m','reproductions.phase2_optimization.'+module,*map(str,argv)],check=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 train=Path('runs/phase2_optimization/stage0_20261128a/fast20/statistics/trajectories.npz');val=Path('runs/phase2_optimization/extension_20261128a/ddim_20/statistics/trajectories.npz')
 run('oracle_candidates','--source',train,'--checkpoint',a.checkpoint,'--output',a.output/'oracle_train')
 rows=[r for r in csv.DictReader((a.output/'oracle_train'/'ranking.csv').open()) if int(r['k'])==4];envs=sorted({r['seed'] for r in rows});diff=np.array([np.mean([float(r['selected_minus_random']) for r in rows if r['seed']==e]) for e in envs])
 rng=np.random.default_rng(42);ci=np.quantile(diff[rng.integers(0,len(diff),(20000,len(diff)))].mean(axis=1),[.025,.975])
 evidence=dict(status='ORACLE_TRAIN_GATE',mean_gain=float(diff.mean()),cluster_ci95=ci.tolist(),passed=bool(ci[0]>0),full_evaluation_episodes=0)
 (a.output/'oracle_gate.json').write_text(json.dumps(evidence,indent=2))
 if not evidence['passed']:
  (a.output/'decision.json').write_text(json.dumps(dict(status='STOP_NO_CONFIDENT_ORACLE_VALUE',evidence='oracle_gate.json',full_evaluation_episodes=0)));return
 run('oracle_candidates','--source',val,'--seed-start','28112810','--checkpoint',a.checkpoint,'--output',a.output/'oracle_validation')
 run('train_ranker','--train-oracle',a.output/'oracle_train','--train-source',train,'--validation-oracle',a.output/'oracle_validation','--validation-source',val,'--output',a.output/'ranker')
 gate=json.loads((a.output/'ranker'/'validation.json').read_text())
 if not gate['deploy_gate_passed']:
  (a.output/'decision.json').write_text(json.dumps(dict(status='STOP_HELDOUT_RANK_GATE',evidence='ranker/validation.json',full_evaluation_episodes=0)));return
 run('ranked_eval','--ranker',a.output/'ranker'/'ranker.pt','--validation',a.output/'ranker'/'validation.json','--checkpoint',a.checkpoint,'--output',a.output/'ranked_development')
 (a.output/'decision.json').write_text(json.dumps(dict(status='BOUNDED_SCORER_DEVELOPMENT_COMPLETED_NOT_INDEPENDENT',full_evaluation_episodes=10)))
if __name__=='__main__':main()

"""Closed-loop multi-candidate scorer, gated on positive heldout ranking CI."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from reproductions.phase2_optimization.train_ranker import network,features

class RankedPolicy:
 def __init__(self,base,ranker):
  self.base=base;self.dp=base.dp;self.device=base.device;self.chunk=base.chunk;self.execution=base.execution;self.ranker=ranker
 def reset(self,*args):return self.base.reset(*args)
 def observe(self,obs):return self.base.observe(obs)
 def get_stats(self):return self.base.get_stats()
 def predict(self,obs):
  if obs.ndim!=2:raise ValueError('Scorer evaluation requires explicit batch')
  candidates=np.stack([self.base.predict(obs) for _ in range(4)],axis=1)
  x=np.stack([features(o,c) for o,cs in zip(obs,candidates) for c in cs])
  with torch.no_grad():scores=self.ranker(torch.from_numpy(x).to(self.device)).reshape(len(obs),4).cpu().numpy()
  return candidates[np.arange(len(obs)),np.argmax(scores,axis=1)]

def main():
 p=argparse.ArgumentParser();p.add_argument('--ranker',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed-start',type=int,default=28112820);a=p.parse_args()
 validation=json.loads(a.validation.read_text())
 if not validation.get('deploy_gate_passed'):raise ValueError('Heldout ranking gate failed; scorer deployment prohibited')
 from reproductions.acceleration_methods import evaluate_roster as roster
 from reproductions.adapters.fast_diffusion import load_fast_diffusion
 def selected(args,device):
  saved=torch.load(a.ranker,map_location='cpu',weights_only=False);ranker=network();ranker.load_state_dict(saved['model']);ranker.eval().to(device)
  return RankedPolicy(load_fast_diffusion(a.checkpoint,device,'pusht',10,8,rollout_batch=10),ranker),'ranked_fast10_K4'
 roster.selected_policy=selected
 sys.argv=[sys.argv[0],'--model','fast','--nfe','10','--checkpoint',str(a.checkpoint),'--upstream','third_party/mip_20261126','--output',str(a.output),'--seed-start',str(a.seed_start)]
 roster.main()
 summary=a.output/'statistics'/'summary.json';d=json.loads(summary.read_text());d.update(candidate_count=4,scorer_parameters=sum(p.numel() for p in network().parameters()),ranker_path=str(a.ranker),cost_note='All4 Fast10 candidates and CPU/GPU scorer synchronization included in adapter time; true NFE40 per decision')
 summary.write_text(json.dumps(d,indent=2))
if __name__=='__main__':main()

"""Deployment-only project distilled DDIM grid, no teacher model forward."""
import argparse,json,sys
from types import MethodType
from pathlib import Path
import torch
from reproductions.adapters.baselines import load_baseline
from reproductions.phase2_optimization.distill import transition

def load_distilled(base,student,device):
 p=load_baseline(base,torch.device('cpu'),'pusht','dp')
 saved=torch.load(student,map_location='cpu',weights_only=False)
 p.dp.model.load_state_dict(saved['student'],strict=True)
 grid=saved['manifest']['student_grid'];dp=p.dp
 @torch.no_grad()
 def sample(self,data,mask,local_cond=None,global_cond=None,generator=None,past_acs=None,**kwargs):
  if past_acs is not None:raise ValueError('No cache supported')
  x=torch.randn(data.shape,dtype=data.dtype,device=data.device,generator=generator)
  alpha=self.noise_scheduler.alphas_cumprod.to(data.device)
  for k,t in enumerate(grid):
   x[mask]=data[mask];eps=self.model(x,t,local_cond=local_cond,global_cond=global_cond)
   v=grid[k+1] if k+1<len(grid) else -1
   av=alpha[v] if v>=0 else torch.ones((),device=x.device)
   x=transition(x,eps,alpha[t],av)
  x[mask]=data[mask]
  return x
 dp.conditional_sample=MethodType(sample,dp);dp.kwargs={};dp.n_action_steps=8;dp.to(device)
 p.device=device;p.chunk=8;p.method='project_distilled'+str(len(grid));p.execution=dict(student_grid=grid,parameter_count=sum(x.numel() for x in dp.model.parameters()),online_teacher_calls=0,original_network_architecture=True)
 return p

def main():
 p=argparse.ArgumentParser()
 for k in ('checkpoint','student','output'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--seed-start',type=int,default=28112800);p.add_argument('--media',action='store_true');a=p.parse_args()
 if a.media:
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 from reproductions.acceleration_methods import evaluate_roster as r
 def selected(args,device):
  policy=load_distilled(a.checkpoint,a.student,device)
  return policy,'phase2-distilled'+str(len(policy.execution['student_grid']))
 r.selected_policy=selected
 sys.argv=[sys.argv[0],'--model','fast','--nfe','10','--chunk','8','--checkpoint',str(a.checkpoint),'--upstream','third_party/mip_20261126','--seed-start',str(a.seed_start),'--output',str(a.output)]
 if a.media:sys.argv.append('--media')
 r.main()
 from reproductions.adapters.mip_policy import sha256
 for phase in ('statistics','media'):
  summary_path=a.output/phase/'summary.json'
  if not summary_path.exists():continue
  summary=json.loads(summary_path.read_text());summary.update(weight_sha256=sha256(a.student),student_sha256=sha256(a.student),normalizer_source_sha256=sha256(a.checkpoint),online_teacher_calls=0,original_dp_unet_calls=0,student_network_calls=summary['nfe'])
  summary_path.write_text(json.dumps(summary,indent=2))
 (a.output/'student_source.json').write_text(json.dumps(dict(student=str(a.student),online_teacher_calls=0,scope='project_adaptation_development')))
if __name__=='__main__':main()

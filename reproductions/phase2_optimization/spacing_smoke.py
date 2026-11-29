"""CPU grid and official uniform-step exact-equivalence assertions."""
import json,torch
from diffusers import DDIMScheduler
from reproductions.phase2_optimization.spacing import install,schedule

def main():
 rows=[]
 for n in (6,10):
  ref=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',clip_sample=True);ref.set_timesteps(n)
  other=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',clip_sample=True)
  install(other,n)
  assert torch.equal(ref.timesteps,other.timesteps)
  torch.manual_seed(42);x=torch.randn(2,16,2)
  for t in ref.timesteps:
   eps=torch.randn_like(x)
   a=ref.step(eps,t,x).prev_sample;b=other.step(eps,t,x).prev_sample
   assert torch.equal(a,b),(n,int(t),float((a-b).abs().max()))
   x=a
  for endpoint in ('legacy','full'):
   for kind in ('uniform','quadratic','cosine','logsnr','high','low'):
    ts=schedule(ref.alphas_cumprod.numpy(),n,kind,endpoint)
    assert len(ts)==n and len(set(ts))==n and min(ts)>=0 and max(ts)<100
  rows.append(dict(nfe=n,uniform_exact=True,grids_valid=True,status='CPU_INTERFACE_ONLY'))
 print(json.dumps(rows,indent=2))
if __name__=='__main__':main()

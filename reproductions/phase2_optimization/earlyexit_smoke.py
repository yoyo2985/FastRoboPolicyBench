"""CPU regression: early exit returns clean x0, preserves condition and minimum NFE."""
from types import SimpleNamespace
import torch
from reproductions.phase2_optimization.adaptive import install_early_exit

class Scheduler:
    def set_timesteps(self,n):self.timesteps=list(range(n-1,-1,-1))
    def step(self,eps,t,x,**kwargs):
        return SimpleNamespace(pred_original_sample=torch.ones_like(x)*.25,prev_sample=torch.ones_like(x)*99)

def main():
    p=SimpleNamespace(noise_scheduler=Scheduler(),num_inference_steps=20,n_obs_steps=2,oa_step_convention=True,n_action_steps=8,action_dim=2,model=lambda x,t,**kwargs:torch.zeros_like(x))
    install_early_exit(p,6,.03,2)
    data=torch.zeros(2,16,2);mask=torch.zeros_like(data,dtype=torch.bool);mask[:,0]=True
    data[:,0]=.75
    output=p.conditional_sample(data,mask)
    assert p.early_exit_nfe==6 and p.early_exit_triggered
    assert torch.equal(output[mask],data[mask])
    assert torch.equal(output[~mask],torch.ones_like(output[~mask])*.25)
    print('CPU_EARLYEXIT_CLEAN_X0_MINIMUM_CONDITION_PASSED')

if __name__=='__main__':main()

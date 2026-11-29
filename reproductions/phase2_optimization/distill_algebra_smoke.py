"""CPU algebra test, not learned-policy quality evidence."""
import json
import torch
from reproductions.phase2_optimization.distill import transition

def main():
 torch.manual_seed(42);x=torch.randn(16,16,22,dtype=torch.float64);e1=torch.randn_like(x);e2=torch.randn_like(x)
 at=torch.tensor(.12,dtype=x.dtype);au=torch.tensor(.25,dtype=x.dtype);av=torch.tensor(.51,dtype=x.dtype)
 mid=transition(x,e1,at,au,False);end=transition(mid,e2,au,av,False)
 coefficient=(1-av).sqrt()-(av/at).sqrt()*(1-at).sqrt()
 target=(end-(av/at).sqrt()*x)/coefficient
 recomposed=transition(x,target,at,av,False)
 error=float((recomposed-end).abs().max());assert error<1e-12
 clipped=transition(x,target,at,av,True)
 assert torch.isfinite(clipped).all()
 print(json.dumps(dict(status='CPU_ALGEBRA_VERIFIED',unclipped_composition_max_error=error,clipped_endpoint_difference=float((clipped-end).square().mean()),training_objective='clipped endpoint mse avoids assuming exact epsilon realizability')))
if __name__=='__main__':main()

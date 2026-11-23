"""Official CTM core shape/gradient check; not trained consistency policy."""
import argparse
import json
from pathlib import Path
import sys
import time
import torch


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.upstream.resolve()))
    torch.set_num_threads(4);torch.manual_seed(42)
    started=time.perf_counter()
    result={'scope':'official tiny CTM network synthetic core smoke only; NOT distillation',
            'teacher_loaded':False,'closed_loop':False,'optimizer_updates':1,'device':'cpu'}
    try:
        from consistency_policy.student.ctm_policy import CTMPPUnetHybridImagePolicy
        result['full_policy_import']='OK'
    except Exception as error:
        result['full_policy_import']=repr(error)
    from consistency_policy.ctm_unet import CTMConditionalUnet1D
    model=CTMConditionalUnet1D(input_dim=2,global_cond_dim=40,diffusion_step_embed_dim=32,
                              down_dims=[32,64],n_groups=8).train()
    x=torch.randn(2,16,2);cond=torch.randn(2,40)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    y=model(x,torch.ones(2),torch.zeros(2),global_cond=cond)
    assert y.shape==x.shape
    loss=y.square().mean();loss.backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    optimizer.step();model.eval()
    with torch.no_grad(): expected=model(x,torch.ones(2),torch.zeros(2),global_cond=cond)
    torch.save(model.state_dict(),a.output/'synthetic_core.pt')
    model.load_state_dict(torch.load(a.output/'synthetic_core.pt',weights_only=True),strict=True)
    with torch.no_grad(): torch.testing.assert_close(model(x,torch.ones(2),torch.zeros(2),global_cond=cond),expected,rtol=0,atol=0)
    result.update(status='PARTIAL',core_smoke='VERIFIED',shape=list(y.shape),loss=float(loss),
                  torch=str(torch.__version__),seconds=time.perf_counter()-started,
                  parameters=sum(v.numel() for v in model.parameters()))
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()

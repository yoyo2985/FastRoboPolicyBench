"""Real-data core gradient/reload gate, not a trained-policy quality result."""
import argparse
import io
import json
from pathlib import Path
import time
import traceback
import torch
import numpy as np
from reproductions.adapters.flow_family import components
from reproductions.datasets.episodes import load_pusht,episode_split
from reproductions.datasets.policy_windows import PolicyWindows


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ('upstream','archive','normalizer_checkpoint','output'):
        p.add_argument('--'+key.replace('_','-'),type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    saved=torch.load(a.normalizer_checkpoint,map_location='cpu',weights_only=False)
    norm={k:v.cuda() for k,v in saved['normalizer'].items()}
    train,_=episode_split(load_pusht(a.archive),42,.1);dataset=PolicyWindows(train)
    samples=[dataset[i] for i in (10,100)]
    x=torch.from_numpy(np.stack([s['obs'] for s in samples])).float().cuda()
    y=torch.from_numpy(np.stack([s['action'] for s in samples])).float().cuda()
    x=x*norm['obs.scale']+norm['obs.offset'];y=y*norm['action.scale']+norm['action.offset']
    results=[]
    for method in ('mip','flow','psd','mf'):
        start=time.perf_counter();result=dict(method=method,scope='2 real windows, one gradient update; not trained policy')
        try:
            torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
            flow,encoder,config,loss_fn,sampler,interp=components(a.upstream,method,'cuda')
            params=list(flow.parameters())+list(encoder.parameters())
            optimizer=torch.optim.AdamW(params,lr=config.lr,weight_decay=config.weight_decay)
            loss,info=loss_fn(config,flow,encoder,interp,y,x,torch.full((2,),.5,device='cuda'))
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
            optimizer.step();flow.eval();encoder.eval()
            with torch.no_grad():first=sampler(config,flow,encoder,torch.zeros_like(y),x)
            buffer=io.BytesIO();torch.save(dict(flow=flow.state_dict(),encoder=encoder.state_dict()),buffer)
            buffer.seek(0);reloaded=torch.load(buffer,weights_only=True)
            flow.load_state_dict(reloaded['flow'],strict=True);encoder.load_state_dict(reloaded['encoder'],strict=True)
            with torch.no_grad():second=sampler(config,flow,encoder,torch.zeros_like(y),x)
            torch.testing.assert_close(first,second,rtol=0,atol=0)
            if first.shape!=(2,16,2) or not torch.isfinite(first).all():raise ValueError('Invalid shape/output')
            result.update(status='VERIFIED',loss=float(loss.detach()),grad_norm=float(grad),
                          checkpoint_reload=True,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                          loss_components={k:float(v) for k,v in info.items()})
        except Exception as error:
            result.update(status='FAILED',error=repr(error),traceback=traceback.format_exc())
        result['seconds']=time.perf_counter()-start;results.append(result)
        (a.output/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(result),flush=True)
    if any(r['status']!='VERIFIED' for r in results):raise SystemExit(2)


if __name__=='__main__':main()

"""Export EMA-only inference artifact; retain full training checkpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from reproductions.adapters.mip_policy import sha256
from reproductions.adapters.flow_family import load_family


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ('checkpoint','output','upstream','observations'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--expected-sha256',required=True)
    a=p.parse_args();torch.set_num_threads(4)
    if a.output.exists():raise FileExistsError(a.output)
    if sha256(a.checkpoint)!=a.expected_sha256:raise ValueError('Source receipt mismatch')
    full=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    small={k:full[k] for k in ('ema_flow','ema_encoder','normalizer','manifest','step')}
    small.update(source_checkpoint_sha256=a.expected_sha256,artifact_scope='inference_only_no_optimizer_or_resume')
    torch.save(small,a.output)
    obs=np.load(a.observations)['0_states'][0,:20].astype(np.float32)[None]
    original=load_family(a.checkpoint,a.upstream,'cpu',8,10)
    exported=load_family(a.output,a.upstream,'cpu',8,10)
    original.reset(1,42);exported.reset(1,42)
    np.testing.assert_array_equal(original.predict(obs),exported.predict(obs))
    report=dict(status='VERIFIED',source_sha256=a.expected_sha256,deployment_sha256=sha256(a.output),
                bytes=a.output.stat().st_size,source_bytes=a.checkpoint.stat().st_size,checkpoint_step=small['step'],
                scope='EMA tensors unchanged; one real-state output exactly equal; full training source retained')
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()

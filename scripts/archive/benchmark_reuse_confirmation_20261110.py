"""Single-environment policy latency, separate from scored simulation rollouts."""
import argparse,contextlib,hashlib,io,json
from pathlib import Path
import numpy as np
import torch
import plan_transfer_state_20261110 as m
ROOT=Path('/mnt/d/CPS-runtime/runs/reuse_confirmation_20261110')

@torch.no_grad()
def main(a):
    out=ROOT/m.TASK/'batch1_latency'/a.method;out.mkdir(parents=True,exist_ok=False)
    p,cfg,source=m.load(0,'rti_clip' if a.method=='rti' else 'dp',out,1)
    model=ROOT/m.TASK/'train0/student.pt'
    policy=m.Student(p,torch.load(model,map_location='cpu'),10,2,.25,.05) if a.method=='student' else p
    old=(Path('/mnt/d/CPS-runtime/runs/square_plan_distill_20261109/train0') if m.TASK=='square'
         else Path('/mnt/d/CPS-runtime/runs/plan_transfer_20261110')/m.TASK/'train0')
    raw,ends,eps,provenance=m.training_observations(m.TASK,p,cfg,old)
    starts=np.r_[0,ends[:-1]];valid=json.loads((old/'teacher_data.json').read_text())['valid_ids']
    eligible=[e for e in valid if ends[e]-starts[e]>=162]
    ep=eligible[0] if eligible else max(valid,key=lambda e:ends[e]-starts[e])
    seq=np.asarray(raw[int(starts[ep]):int(ends[ep])],dtype=np.float32);assert len(seq)>=2
    obs=seq[np.arange(162)%len(seq)]
    timeline=torch.as_tensor(np.stack([obs[t:t+2] for t in range(160)]),device='cuda')
    def od(t):
        d={'obs':timeline[t:t+1]}
        if m.TASK=='pusht':
            assert cfg.task.env_runner.keypoint_visible_rate==1.
            d['obs_mask']=torch.ones_like(d['obs'],dtype=torch.bool)
        return d
    measured=m.base.MeasuredPolicy(policy,a.method=='rti');measured.reset()
    for i in range(6):
        with contextlib.redirect_stdout(io.StringIO()):measured.predict_action(od(i))
    measured.calls.clear();measured.reset();torch.manual_seed(42);tick=0
    while tick<160:
        with contextlib.redirect_stdout(io.StringIO()):r=measured.predict_action(od(tick))
        tick+=r['action'].shape[1]
    calls=measured.calls;groups={}
    for name,sel in [('all',calls),('initial',[c for c in calls if c['initial']]),
                    ('regular',[c for c in calls if not c['initial']]),
                    ('full_refresh',[c for c in calls if c['nfe']==100]),
                    ('small_update',[c for c in calls if c['nfe']==0])]:
        if sel:
            ms=[c['ms'] for c in sel];groups[name]={'n':len(sel),'mean_ms':float(np.mean(ms)),
              'median_ms':float(np.median(ms)),'p95_ms':float(np.quantile(ms,.95)),'max_ms':float(max(ms))}
    summary={'task':m.TASK,'method':a.method,'batch':1,'control_steps':tick,
      'action_steps_per_round':calls[0]['action_steps'],'denoiser_calls':sum(c['nfe'] for c in calls),
      'groups':groups,'amortized_ms_per_control_step':sum(c['ms'] for c in calls)/tick,
      'input_episode':int(ep),'short_episode_repeated':len(seq)<162,
      'timeline_sha256':hashlib.sha256(obs.tobytes()).hexdigest(),'data':provenance,'source':source,
      'student_sha256':hashlib.sha256(model.read_bytes()).hexdigest() if a.method=='student' else None,
      'protocol':'same held-out state timeline across methods; six warmup calls excluded; CUDA synchronized; input tensors already on GPU; no task score inferred'}
    m.dump(out/'calls.json',calls);m.dump(out/'summary.json',summary);print(json.dumps(summary))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True)
    ap.add_argument('--method',choices=['dp','rti','student'],required=True);main(ap.parse_args())

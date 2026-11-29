"""Original frozen DP weights on an exact distilled grid; no student forwards."""
import argparse,json,hashlib,time,csv
from pathlib import Path
from types import SimpleNamespace
import torch
from reproductions.adapters.baselines import load_baseline
from reproductions.phase2_optimization.distill_eval import load_distilled
from reproductions.evaluation.pusht import make_env,evaluate,TimedPolicy

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_reference(checkpoint,grid_checkpoint,device):
    # Both loads are CPU-only: restoring original weights precedes all forwards.
    policy=load_distilled(checkpoint,grid_checkpoint,torch.device('cpu'))
    original=load_baseline(checkpoint,torch.device('cpu'),'pusht','dp')
    policy.dp.model.load_state_dict(original.dp.model.state_dict(),strict=True)
    del original
    policy.dp.to(device);policy.device=device;policy.method='original_dp_exact_student_grid'
    policy.execution.update(online_teacher_calls=None,original_dp_weights=True,student_forward_calls=0)
    return policy

def main():
    p=argparse.ArgumentParser()
    for key in ('checkpoint','grid-checkpoint','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--seed-start',type=int,default=28112800);p.add_argument('--inference-seed',type=int,default=42)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if a.seed_start!=28112800 or a.episodes!=20:raise ValueError('This causal ablation is restricted to the twenty registered development scenes')
    request=dict(policy='original_dp_exact_student_grid',checkpoint=str(a.checkpoint),grid_checkpoint=str(a.grid_checkpoint),episodes=a.episodes,seed_start=a.seed_start,inference_seed=a.inference_seed,precision='fp32',tf32_matmul=False,tf32_cudnn=False,batch=10,chunk=8)
    (a.output/'request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda');start=time.perf_counter();policy=load_reference(a.checkpoint,a.grid_checkpoint,device);startup=time.perf_counter()-start
    envs=[make_env() for _ in range(10)]
    args=SimpleNamespace(task='pusht',method='phase2_grid_reference',checkpoint=a.checkpoint,inference_seed=a.inference_seed,seed_start=a.seed_start,episodes=a.episodes,rollout_batch=10,batch10=False,output=a.output)
    try:evaluate(envs,TimedPolicy(policy,device),args,device)
    finally:
        for env in envs:env.close()
    s=json.loads((a.output/'summary.json').read_text())
    grid=policy.execution['student_grid']
    calls=list(csv.DictReader((a.output/'calls.csv').open(encoding='utf-8')))
    if any(int(row['nfe'])!=len(grid) for row in calls):raise RuntimeError('Actual hooked NFE differs from saved grid')
    s.update(scope='DEVELOPMENT_ONLY',policy_type='original_dp_exact_student_grid',weight_sha256=sha(a.checkpoint),grid_checkpoint_sha256=sha(a.grid_checkpoint),source_sha256=sha(__file__),student_grid=grid,nfe_per_decision=len(grid),original_dp_unet_calls=s['nfe'],student_network_calls=0,action_chunk=8,precision='fp32',tf32_matmul=False,tf32_cudnn=False,startup_seconds=startup)
    (a.output/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    print(json.dumps(s,indent=2))

if __name__=='__main__':main()

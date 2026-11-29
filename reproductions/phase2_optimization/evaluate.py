"""Phase2 scheduler evaluation using the untouched historical roster evaluator."""
import argparse
import json
from pathlib import Path
import sys
import torch
from reproductions.adapters.baselines import load_baseline
from reproductions.phase2_optimization.samplers import configure_scheduler


def load(checkpoint, device, scheduler, nfe, chunk):
    p = load_baseline(checkpoint, torch.device('cpu'), 'pusht', 'dp', rollout_batch=10)
    p.execution = configure_scheduler(p.dp, scheduler, nfe, chunk)
    p.dp.to(device)
    p.device, p.chunk, p.method = device, chunk, scheduler
    p.execution['parameter_count'] = sum(x.numel() for x in p.dp.model.parameters())
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scheduler', choices=('ddim','dpmpp','dpmpp_clip','unipc','deis'), required=True)
    parser.add_argument('--parity', action='store_true')
    parser.add_argument('--nfe', type=int, default=20)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=28112800)
    parser.add_argument('--inference-seed', type=int, default=42)
    a = parser.parse_args()
    if a.parity:
        from reproductions.adapters.fast_diffusion import load_fast_diffusion
        from reproductions.evaluation.pusht import make_env, seed_inference, observation as prepare_observation
        import numpy as np
        env=make_env(); env.seed(a.seed_start)
        try:
            observation=env.reset()
            if isinstance(observation, tuple): observation=observation[0]
            observation=np.repeat(prepare_observation(observation)[None],10,axis=0)
            reference=load_fast_diffusion(a.checkpoint,torch.device('cuda'),'pusht',20,8,rollout_batch=10)
            candidate=load(a.checkpoint,torch.device('cuda'),'ddim',20,8)
            reference.reset(10,a.inference_seed); candidate.reset(10,a.inference_seed)
            seed_inference(a.inference_seed); expected=reference.predict(observation)
            seed_inference(a.inference_seed); actual=candidate.predict(observation)
            result=dict(exact_equal=bool(np.array_equal(expected,actual)),max_error=float(np.max(np.abs(expected-actual))),scope='single initial observation batch10',inference_seed=a.inference_seed)
            a.output.mkdir(parents=True,exist_ok=False)
            (a.output/'parity.json').write_text(json.dumps(result,indent=2,default=lambda x:x.tolist()))
            if not result['exact_equal']: raise RuntimeError(str(result))
            print(json.dumps(result)); return
        finally: env.close()
    from reproductions.acceleration_methods import evaluate_roster as roster
    execution = {}
    def selected(args,device):
        p=load(args.checkpoint,device,a.scheduler,a.nfe,8)
        execution.update(p.execution)
        return p, 'phase2-'+a.scheduler+'-'+str(a.nfe)
    original_evaluate = roster.evaluate
    original_seed_inference = roster.seed_inference
    def evaluate_with_seed(envs, timed_policy, args, device):
        args.inference_seed = a.inference_seed
        assert args.inference_seed == a.inference_seed
        return original_evaluate(envs, timed_policy, args, device)
    def seed_with_requested_value(_historical_seed):
        return original_seed_inference(a.inference_seed)
    roster.evaluate = evaluate_with_seed
    roster.seed_inference = seed_with_requested_value
    roster.selected_policy=selected
    sys.argv=[sys.argv[0],'--model','fast','--nfe',str(a.nfe),'--chunk','8','--seed-start',str(a.seed_start),'--checkpoint',str(a.checkpoint),'--upstream','third_party/mip_20261126','--output',str(a.output)]
    roster.main()
    summary = json.loads((a.output/'statistics'/'summary.json').read_text())
    if summary['inference_seed'] != a.inference_seed:
        raise RuntimeError('Recorded inference seed differs from requested seed')
    (a.output/'scheduler.json').write_text(json.dumps(dict(execution=execution,inference_seed=a.inference_seed,scope='development_only',finite_check='Includes one GPU finite-check synchronization per decision'),indent=2,default=lambda x:x.tolist()))

if __name__=='__main__': main()

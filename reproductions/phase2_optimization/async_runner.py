"""General phase2 Push-T runner, frozen scoring, explicit precision and budgets."""
import argparse,csv,json,time,traceback,hashlib,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from reproductions.adapters.fast_diffusion import load_fast_diffusion
from reproductions.evaluation.pusht import make_env,evaluate,TimedPolicy
from reproductions.phase2_optimization.adaptive import AdaptivePolicy
from reproductions.phase2_optimization.async_control import AsyncPolicy

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gated',action='store_true');p.add_argument('--period',type=float,default=0.);p.add_argument('--delay',type=float,default=0.);p.add_argument('--unaligned',action='store_true')
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--batch',type=int,default=10)
    p.add_argument('--seed-start',type=int,default=28112800);p.add_argument('--inference-seed',type=int,default=42)
    p.add_argument('--policy',choices=('fast','dp','flow'),default='fast');p.add_argument('--upstream',type=Path,default=Path('third_party/mip_20261126'))
    p.add_argument('--nfe',type=int,default=10);p.add_argument('--low',type=int,default=6)
    p.add_argument('--chunk',type=int,choices=(1,2,4,6,8),default=8)
    p.add_argument('--mode',choices=('fixed','state','earlyexit','disagreement'),default='fixed')
    p.add_argument('--chunk-mode',choices=('fixed','state','plan','interrupt'),default='fixed')
    p.add_argument('--threshold',type=float,default=.03)
    p.add_argument('--precision',choices=('fp32','tf32','fp16','bf16'),default='fp32')
    p.add_argument('--graph',action='store_true');p.add_argument('--compile',action='store_true');p.add_argument('--inference-mode',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'request.json').write_text(json.dumps(vars(a),default=str,indent=2))
    envs=[];started=time.perf_counter()
    initial_flags=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
    source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}
    version_result=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
    provenance=dict(source_hashes=source_hashes,git_head=version_result.stdout.strip(),torch=str(torch.__version__),cuda=torch.version.cuda,initial_flags=initial_flags,requested_precision=a.precision)
    (a.output/'source_provenance.json').write_text(json.dumps(provenance,indent=2))
    try:
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=a.precision=='tf32';torch.backends.cudnn.allow_tf32=a.precision=='tf32'
        device=torch.device('cuda')
        if a.policy=='dp':
            from reproductions.adapters.baselines import load_baseline
            base=load_baseline(a.checkpoint,device,'pusht','dp',rollout_batch=a.batch,use_graph=a.graph)
        elif a.policy=='flow':
            from reproductions.adapters.flow_family import load_family
            base=load_family(a.checkpoint,a.upstream,device,a.chunk,a.nfe)
        else:base=load_fast_diffusion(a.checkpoint,device,'pusht',a.nfe,a.chunk,rollout_batch=a.batch,use_graph=a.graph)
        if a.policy=='flow' and a.graph:raise ValueError('NOT_AVAILABLE: Flow CUDA Graph capture not implemented; do not claim graph results')
        if a.compile:
            if a.policy=='flow':base.flow.net=torch.compile(base.flow.net)
            else:base.dp.model=torch.compile(base.dp.model)
        policy=AsyncPolicy(base,execute=2,period=a.period,delay=a.delay,alignment=not a.unaligned,gate=a.threshold if a.gated else None,precision=a.precision,inference_mode=a.inference_mode)
        original=policy.predict
        def predict(obs):
            with torch.inference_mode(a.inference_mode),torch.autocast('cuda',enabled=a.precision in ('fp16','bf16'),dtype=torch.float16 if a.precision=='fp16' else torch.bfloat16):return original(obs)
        policy.predict=predict
        startup=time.perf_counter()-started
        envs=[make_env() for _ in range(a.batch)]
        args=SimpleNamespace(task='pusht',method='phase2',checkpoint=a.checkpoint,inference_seed=a.inference_seed,seed_start=a.seed_start,episodes=a.episodes,rollout_batch=a.batch,batch10=False,output=a.output)
        evaluate(envs[0] if a.batch==1 else envs,TimedPolicy(policy,device),args,device)
        policy.close()
        (a.output/'async_jobs.json').write_text(json.dumps(dict(jobs=policy.jobs,events=policy.events,wall_trace=policy.wall_trace,total_nfe_including_discarded=sum(j['nfe'] for j in policy.jobs)),indent=2))
        rows=list(csv.DictReader((a.output/'calls.csv').open()))
        delays=[float(r['prediction_ms']) for r in rows]
        summary=json.loads((a.output/'summary.json').read_text())
        actual_ages=[e['observation_age_steps'] for e in policy.events]
        summary.update(async_total_nfe_including_drained_discarded=sum(j['nfe'] for j in policy.jobs),async_jobs_count=len(policy.jobs),async_counting_scope='all worker jobs after close/drain, including unconsumed or discarded plans; original nfe/calls retain published-plan semantics',observation_age_steps_actual=dict(mean=float(np.mean(actual_ages)),p95=float(np.percentile(actual_ages,95)),max=max(actual_ages),count=len(actual_ages)),observation_age_scope='control_tick minus cached plan observation_tick at every delivery, including cache reuse and unaligned; plan_action_offset and temporal_misalignment_steps stored per event')
        summary.update(source_provenance=provenance,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,scope='DEVELOPMENT_ONLY',startup_seconds=startup,precision=a.precision,chunk=a.chunk,adaptive_mode=a.mode,chunk_mode=a.chunk_mode,p99_ms=float(np.percentile(delays,99)),max_ms=max(delays),first_ms=delays[0],deadline_ms=(a.period*2*1000 if a.period else 100),deadline_violation_rate=float(np.mean(np.array(delays)>(a.period*2*1000 if a.period else 100))),simulated_control_period_seconds=a.period,injected_inference_delay_seconds=a.delay,deadline_scope='residual synchronized adapter wait; excludes worker compute overlapped with physics; no period means descriptive100ms',graph=a.graph,compile=a.compile)
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
        (a.output/'controller_last_group.json').write_text(json.dumps(getattr(policy,"logs",[]),indent=2))
    except BaseException as e:
        (a.output/'failure.json').write_text(json.dumps(dict(status='FAILED',error=str(e),traceback=traceback.format_exc()),indent=2));raise
    finally:
        for env in envs:env.close()

if __name__=='__main__':main()

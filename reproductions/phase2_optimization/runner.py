"""General phase2 Push-T runner, frozen scoring, explicit precision and budgets."""
import argparse,csv,json,time,traceback,hashlib,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from reproductions.adapters.fast_diffusion import load_fast_diffusion
from reproductions.evaluation.pusht import make_env,evaluate,TimedPolicy
from reproductions.phase2_optimization.adaptive import AdaptivePolicy

def distilled_policy(checkpoint,student,device,loader=None):
    if student is None:raise ValueError('--policy distilled requires --student')
    if loader is None:
        from reproductions.phase2_optimization.distill_eval import load_distilled
        loader=load_distilled
    return loader(checkpoint,student,device)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--batch',type=int,default=10)
    p.add_argument('--seed-start',type=int,default=28112800);p.add_argument('--inference-seed',type=int,default=42)
    p.add_argument('--policy',choices=('fast','dp','flow','distilled'),default='fast');p.add_argument('--upstream',type=Path,default=Path('third_party/mip_20261126'));p.add_argument('--student',type=Path)
    p.add_argument('--nfe',type=int,default=10);p.add_argument('--low',type=int,default=6)
    p.add_argument('--chunk',type=int,choices=(1,2,4,6,8),default=8)
    p.add_argument('--mode',choices=('fixed','state','earlyexit','disagreement'),default='fixed')
    p.add_argument('--chunk-mode',choices=('fixed','state','plan','interrupt'),default='fixed')
    p.add_argument('--threshold',type=float,default=.03)
    p.add_argument('--precision',choices=('fp32','tf32','fp16','bf16'),default='fp32')
    p.add_argument('--record-trajectories',action='store_true');p.add_argument('--graph',action='store_true');p.add_argument('--compile',action='store_true');p.add_argument('--inference-mode',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'request.json').write_text(json.dumps(vars(a),default=str,indent=2))
    envs=[];started=time.perf_counter()
    initial_flags=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
    source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}
    version_result=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
    provenance=dict(source_hashes=source_hashes,git_head=version_result.stdout.strip(),torch=str(torch.__version__),cuda=torch.version.cuda,initial_flags=initial_flags,requested_precision=a.precision)
    if a.policy=='distilled':
        if a.student is None:raise ValueError('--policy distilled requires --student')
        provenance.update(student_path=str(a.student),student_sha256=hashlib.sha256(a.student.read_bytes()).hexdigest(),normalizer_source_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
    (a.output/'source_provenance.json').write_text(json.dumps(provenance,indent=2))
    try:
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=a.precision=='tf32';torch.backends.cudnn.allow_tf32=a.precision=='tf32'
        device=torch.device('cuda')
        if a.policy=='dp':
            from reproductions.adapters.baselines import load_baseline
            base=load_baseline(a.checkpoint,device,'pusht','dp',rollout_batch=a.batch,use_graph=a.graph)
        elif a.policy=='distilled':
            if a.graph:raise ValueError('Distilled deployment CUDA Graph is not configured')
            base=distilled_policy(a.checkpoint,a.student,device)
        elif a.policy=='flow':
            from reproductions.adapters.flow_family import load_family
            base=load_family(a.checkpoint,a.upstream,device,a.chunk,a.nfe)
            from reproductions.phase2_optimization.flow_observe import batch_observe
            batch_observe(base)
        else:base=load_fast_diffusion(a.checkpoint,device,'pusht',a.nfe,a.chunk,rollout_batch=a.batch,use_graph=a.graph)
        if a.policy=='flow' and a.graph:
            from reproductions.phase2_optimization.flow_graph import install_flow_graph
            from reproductions.evaluation.pusht import observation
            verification_env=make_env();verification_env.seed(a.seed_start)
            try:verification_obs=np.repeat(observation(verification_env.reset())[None],a.batch,axis=0)
            finally:verification_env.close()
            flow_graph_metadata=install_flow_graph(base,a.batch,verification_obs)
        if a.compile:
            if a.policy=='flow':base.flow.net=torch.compile(base.flow.net)
            else:base.dp.model=torch.compile(base.dp.model)
        policy=base if a.policy in ('flow','dp','distilled') else AdaptivePolicy(base,a.mode,a.low,a.nfe,a.threshold,a.chunk_mode)
        wall_trace=[];trace_origin=time.perf_counter()
        original_observe=policy.observe
        def observe_with_trace(obs):
            wall_trace.append(dict(event="observe",wall=time.perf_counter()-trace_origin));return original_observe(obs)
        policy.observe=observe_with_trace
        original=policy.predict
        def predict_raw(obs):
            with torch.inference_mode(a.inference_mode),torch.autocast('cuda',enabled=a.precision in ('fp16','bf16'),dtype=torch.float16 if a.precision=='fp16' else torch.bfloat16):
                if a.policy=='flow' and obs.ndim==1:return original(obs[None])[0]
                return original(obs)
        def predict(obs):
            begin=time.perf_counter()-trace_origin;result=predict_raw(obs);torch.cuda.synchronize(device);wall_trace.append(dict(event="predict",start=begin,end=time.perf_counter()-trace_origin));return result
        policy.predict=predict
        startup=time.perf_counter()-started
        envs=[make_env() for _ in range(a.batch)]
        if a.record_trajectories:
            from reproductions.phase2_optimization.trace_env import TraceEnv,export_traces
            envs=[TraceEnv(env) for env in envs]
        args=SimpleNamespace(task='pusht',method='phase2',checkpoint=a.checkpoint,inference_seed=a.inference_seed,seed_start=a.seed_start,episodes=a.episodes,rollout_batch=a.batch,batch10=False,output=a.output)
        evaluate(envs[0] if a.batch==1 else envs,TimedPolicy(policy,device),args,device)
        if a.record_trajectories:export_traces(envs,a.output)
        (a.output/'wall_trace.json').write_text(json.dumps(dict(origin='perf_counter relative run',events=wall_trace),indent=2))
        rows=list(csv.DictReader((a.output/'calls.csv').open()))
        delays=[float(r['prediction_ms']) for r in rows]
        summary=json.loads((a.output/'summary.json').read_text())
        actual_nfes=[int(float(row['nfe'])) for row in rows]
        summary.update(nfe_per_decision=actual_nfes[0] if len(set(actual_nfes))==1 else None,nfe_min=min(actual_nfes),nfe_max=max(actual_nfes),mean_nfe_per_controller_call=float(np.mean(actual_nfes)),nfe_accounting='Actual adapter counter deltas; controller cache calls may have zero NFE')
        summary.update(source_provenance=provenance,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,scope='DEVELOPMENT_ONLY',requested_batch=a.batch,realized_max_batch=min(a.batch,a.episodes),startup_seconds=startup,precision=a.precision,chunk=a.chunk,adaptive_mode=a.mode,chunk_mode=a.chunk_mode,p99_ms=float(np.percentile(delays,99)),max_ms=max(delays),first_ms=delays[0],deadline_ms=100,deadline_violation_rate=float(np.mean(np.array(delays)>100)),graph=a.graph,compile=a.compile)
        if a.policy=='flow' and a.graph:summary['flow_graph']=flow_graph_metadata
        if a.policy=='distilled':
            summary.update(weight_sha256=provenance['student_sha256'],student_sha256=provenance['student_sha256'],normalizer_source_sha256=provenance['normalizer_source_sha256'],online_teacher_calls=0,original_dp_unet_calls=0,student_network_calls=summary['nfe'],student_grid=base.execution['student_grid'])
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
        (a.output/'controller_last_group.json').write_text(json.dumps(getattr(policy,"logs",[]),indent=2))
    except BaseException as e:
        (a.output/'failure.json').write_text(json.dumps(dict(status='FAILED',error=str(e),traceback=traceback.format_exc()),indent=2));raise
    finally:
        for env in envs:env.close()

if __name__=='__main__':main()

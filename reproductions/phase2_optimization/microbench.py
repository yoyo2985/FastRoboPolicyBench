"""Real-weight synchronized inference microbenchmark; zero closed-loop episodes."""
import argparse,json,time,traceback,hashlib,os
from pathlib import Path
import numpy as np
import torch
from reproductions.adapters.fast_diffusion import load_fast_diffusion
from reproductions.adapters.flow_family import load_family
from reproductions.evaluation.pusht import make_env,observation,seed_inference

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=('fast','flow'),required=True);p.add_argument('--backend',choices=('fp32','tf32','fp16','bf16','inference','graph','compile','graph_tf32'),required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--upstream',type=Path,default=Path('third_party/mip_20261126'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(status='STARTED',scope='real weight pure inference only; closed-loop episodes0',request={k:str(v) for k,v in vars(a).items()},weight_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),torch=str(torch.__version__),cuda=torch.version.cuda)
    receipt.update(cache_policy='compile subprocess uses new private Inductor/Triton cache paths; driver cache not cleared; not cold GPU',torchinductor_cache_dir=os.environ.get('TORCHINDUCTOR_CACHE_DIR'),triton_cache_dir=os.environ.get('TRITON_CACHE_DIR'))
    torch.set_num_threads(4);device=torch.device('cuda');base=None;ref=None
    def flags(tf32):torch.backends.cuda.matmul.allow_tf32=tf32;torch.backends.cudnn.allow_tf32=tf32
    def load():return load_fast_diffusion(a.checkpoint,device,'pusht',10,8,rollout_batch=10,use_graph=False) if a.policy=='fast' else load_family(a.checkpoint,a.upstream,device,8,10)
    try:
        env=make_env();env.seed(28112800)
        try:obs=np.repeat(observation(env.reset())[None],10,axis=0)
        finally:env.close()
        flags(False);t=time.perf_counter();ref=load();torch.cuda.synchronize();receipt['reference_weight_load_seconds']=time.perf_counter()-t
        ref.reset(10,42);seed_inference(42);expected=ref.predict(obs);torch.cuda.synchronize();del ref;ref=None;torch.cuda.empty_cache()
        flags(a.backend in ('tf32','graph_tf32'));t=time.perf_counter();base=load();torch.cuda.synchronize();receipt['candidate_weight_load_seconds']=time.perf_counter()-t
        receipt['backend_setup_seconds']=0.
        if a.backend in ('graph','graph_tf32'):
            if a.policy=='flow':
                from reproductions.phase2_optimization.flow_graph import install_flow_graph
                start=time.perf_counter();receipt['graph_capture_verification']=install_flow_graph(base,10,obs);receipt['backend_setup_seconds']=time.perf_counter()-start
            from scripts.archive.cuda_graph_execution import verify_and_install_graph
            inputs=dict(obs=torch.zeros((10,2,20),device=device),obs_mask=torch.ones((10,2,20),device=device,dtype=torch.bool))
            if a.policy=='fast':
                t=time.perf_counter();receipt['graph_capture_verification']=verify_and_install_graph(base.dp,inputs,False);torch.cuda.synchronize();receipt['backend_setup_seconds']=time.perf_counter()-t
            receipt['graph_setup_scope']='helper capture plus helper validation and warmup, not capture kernel time alone'
        elif a.backend=='compile':
            t=time.perf_counter()
            if a.policy=='fast':base.dp.model=torch.compile(base.dp.model)
            else:base.flow.net=torch.compile(base.flow.net)
            receipt['backend_setup_seconds']=time.perf_counter()-t;receipt['compile_setup_scope']='lazy torch.compile wrapper construction, not compiler duration'
        def predict():
            base.reset(10,42);seed_inference(42)
            before=base.get_stats()['nfe'];torch.cuda.synchronize();start=time.perf_counter()
            with torch.inference_mode(a.backend=='inference'),torch.autocast('cuda',enabled=a.backend in ('fp16','bf16'),dtype=torch.float16 if a.backend=='fp16' else torch.bfloat16):actual=base.predict(obs)
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            return actual,elapsed,base.get_stats()['nfe']-before
        torch.cuda.reset_peak_memory_stats();actual,cold,nfe=predict();receipt.update(first_process_prediction_ms=cold,first_prediction_nfe=nfe,first_output_max_abs_vs_fp32=float(np.max(np.abs(actual-expected))),first_output_exact_vs_fp32=bool(np.array_equal(actual,expected)))
        warmup=[]
        for _ in range(6):warmup.append(predict()[1])
        steady=[predict() for _ in range(20)];ms=[v[1] for v in steady]
        receipt.update(status='VERIFIED_INFERENCE_ONLY',warmup6_ms=warmup,steady20_ms=ms,steady_nfe=[v[2] for v in steady],steady_output_max_abs_vs_fp32=max(float(np.max(np.abs(v[0]-expected))) for v in steady),steady_p50_ms=float(np.percentile(ms,50)),steady_p95_ms=float(np.percentile(ms,95)),steady_p99_ms=float(np.percentile(ms,99)),steady_max_ms=max(ms),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32)
        if a.backend=='compile':
            from torch._dynamo.utils import compile_times
            receipt['compiler_reported_compile_times_table']=compile_times();receipt['compile_first_prediction_scope']='first process prediction includes lazy compiler execution using private compilation cache; driver/GPU not cold; compiler table reported separately'
    except BaseException as e:receipt.update(status='FAILED',error=str(e),traceback=traceback.format_exc());raise
    finally:(a.output/'microbenchmark.json').write_text(json.dumps(receipt,indent=2,default=str))

if __name__=='__main__':main()

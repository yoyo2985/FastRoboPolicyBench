"""Fixed-batch zero-initialized Flow graph with exact real-observation parity gate."""
import time
import numpy as np
import torch

def install_flow_graph(policy,batch,real_observation):
    if str(policy.device).split(':')[0]!='cuda':raise ValueError('CUDA required')
    if policy.config.loss_type!='flow' or policy.config.sample_mode!='zero':raise ValueError('Only deterministic zero-init Flow supported')
    if policy.config.num_steps not in (6,10):raise ValueError('Audited Flow NFE6/10 only')
    if real_observation.shape!=(batch,20):raise ValueError('Real observation batch mismatch')
    sampler=policy.sampler;nfe=policy.config.num_steps;device=policy.device
    static_obs=torch.zeros((batch,2,20),device=device);static_action=torch.zeros((batch,16,2),device=device)
    def forward():return sampler(policy.config,policy.flow,policy.encoder,static_action,static_obs)
    old_nfe=policy.nfe
    metadata=dict(batch=batch,nfe=nfe,initialization='zero',counter_method='STATIC_GRAPH_VALIDATED_SCHEDULE',fallback='different batch/device/dtype uses original eager sampler')
    try:
        stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device));start=time.perf_counter()
        with torch.cuda.stream(stream),torch.no_grad():
            for _ in range(3):forward()
        torch.cuda.current_stream(device).wait_stream(stream);torch.cuda.synchronize(device);metadata['warmup_seconds']=time.perf_counter()-start
        graph=torch.cuda.CUDAGraph();start=time.perf_counter()
        with torch.no_grad(),torch.cuda.graph(graph):static_output=forward()
        torch.cuda.synchronize(device);metadata['capture_seconds']=time.perf_counter()-start
        frames=np.repeat(np.asarray(real_observation,dtype=np.float32)[:,None,:],2,axis=1)
        inputs=torch.from_numpy(frames).to(device)*policy.norm['obs.scale']+policy.norm['obs.offset']
        start=time.perf_counter()
        with torch.no_grad():
            expected=sampler(policy.config,policy.flow,policy.encoder,static_action,inputs)
            static_obs.copy_(inputs);graph.replay();actual=static_output.clone()
        torch.cuda.synchronize(device);metadata.update(verification_seconds=time.perf_counter()-start,exact_real_observation_equal=bool(torch.equal(expected,actual)),max_abs_error=float((expected-actual).abs().max()),scope='normalized full plan, real initial observation, fixed batch')
        if not metadata['exact_real_observation_equal']:raise RuntimeError('Flow graph exact parity failed: '+str(metadata))
    finally:policy.nfe=old_nfe
    def replay(config,flow,encoder,act0,obs):
        if obs.shape!=static_obs.shape or obs.dtype!=static_obs.dtype or obs.device!=static_obs.device:
            metadata['eager_fallback_calls']=metadata.get('eager_fallback_calls',0)+1
            return sampler(config,flow,encoder,act0,obs)
        static_obs.copy_(obs);graph.replay();policy.nfe+=nfe
        metadata['replay_calls']=metadata.get('replay_calls',0)+1
        return static_output.clone()
    policy.sampler=replay
    policy.execution=getattr(policy,'execution',{});policy.execution['flow_graph']=metadata
    return metadata

"""Threaded inference prototype; worker exclusively owns policy and CUDA calls.

Observations are copied before submission. Stale action prefixes are discarded;
blocking fallback is explicit, never silently executing an exhausted plan.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import time
import numpy as np


class AsyncPolicy:
    def __init__(self,base,execute=2,period=0.,delay=0.,alignment=True,gate=None,precision="fp32",inference_mode=False):
        self.group_id=0;self.precision=precision;self.inference_mode=inference_mode;self.origin=time.perf_counter();self.wall_trace=[];self.base=base;self.execute=execute;self.pool=ThreadPoolExecutor(max_workers=1)
        self.execution=getattr(base,"execution",{});self.events=[];self.jobs=[];self.future=None;self.period=period;self.delay=delay;self.alignment=alignment;self.gate=gate
    def reset(self,batch_size,seed):
        if self.future is not None:self.future.result()
        self.group_id+=1;self.cache_observation_tick=None;self.cache_action_offset=0;self.cache_alignment_offset=0
        self.base.reset(batch_size,seed);self.history=deque(maxlen=2);self.tick=0;self.future=None;self.cache=None;self.completed_stats=dict(model_forward_calls=0,nfe=0,action_chunk=self.execute)
    def observe(self,obs):
        self.wall_trace.append(dict(group_id=self.group_id,event="observe",control_tick=self.tick,wall=time.perf_counter()-self.origin));self.tick+=1;self.history.append(np.atleast_2d(obs).copy())
        if self.period:time.sleep(self.period)
    def _submit(self,state):
        history=[x.copy() for x in self.history] or [state.copy(),state.copy()]
        stamp=self.tick;group_id=self.group_id;started=time.perf_counter()
        def work():
            self.base.history.clear();self.base.history.extend(history)
            before=self.base.get_stats().copy()
            worker_start=time.perf_counter()
            import torch
            with torch.inference_mode(self.inference_mode),torch.autocast("cuda",enabled=self.precision in ("fp16","bf16"),dtype=torch.float16 if self.precision=="fp16" else torch.bfloat16):
                worker_autocast_enabled=torch.is_autocast_enabled();worker_autocast_dtype=str(torch.get_autocast_gpu_dtype());worker_inference_enabled=torch.is_inference_mode_enabled()
                plan=self.base.predict(state.copy())
            import torch
            if str(self.base.device).startswith('cuda'):torch.cuda.synchronize(self.base.device)
            gpu_elapsed=time.perf_counter()-started
            after=self.base.get_stats().copy()
            self.jobs.append(dict(group_id=group_id,nfe=after['nfe']-before['nfe'],adapter_inference_ms=gpu_elapsed*1000,observation_tick=stamp,submit_wall=started-self.origin,start_wall=worker_start-self.origin,gpu_done_wall=time.perf_counter()-self.origin,worker_precision=self.precision,worker_inference_mode=self.inference_mode,worker_autocast_enabled=worker_autocast_enabled,worker_autocast_dtype=worker_autocast_dtype,worker_actual_inference_mode=worker_inference_enabled))
            if self.delay:time.sleep(self.delay)
            self.jobs[-1]["after_delay_wall"]=time.perf_counter()-self.origin
            return plan,stamp,gpu_elapsed,self.base.get_stats().copy()
        self.future=self.pool.submit(work)
    def get_stats(self):return self.completed_stats.copy()
    def predict(self,obs):
        predict_start=time.perf_counter()-self.origin;state=np.atleast_2d(obs);single=obs.ndim==1;waited=False;age=0
        if self.future is None:self._submit(state)
        if self.future.done() or self.cache is None or self.cache.shape[1]<self.execute:
            waited=not self.future.done();plan,stamp,latency,stats=self.future.result();self.completed_stats=stats;age=self.tick-stamp
            if not self.alignment:age=0
            disagreement=(float(np.max(np.abs(plan[:,age:age+1]-self.cache[:,:1])))/512. if self.cache is not None and self.cache.shape[1] and age<plan.shape[1] else 0.)
            if age>=plan.shape[1] or (self.gate is not None and disagreement>self.gate):
                self._submit(state);plan,stamp,latency,stats=self.future.result();self.completed_stats=stats;age=0;waited=True
            self.cache=plan[:,age:];self.future=None
            self.cache_observation_tick=stamp;self.cache_action_offset=age;self.cache_alignment_offset=age
        result=self.cache[:,:self.execute];self.cache=self.cache[:,self.execute:]
        actual_age=self.tick-self.cache_observation_tick;action_offset=self.cache_action_offset
        self.cache_action_offset+=result.shape[1]
        if self.future is None:self._submit(state)
        self.events.append(dict(group_id=self.group_id,observation_tick=self.cache_observation_tick,control_tick=self.tick,observation_age_steps=actual_age,legacy_alignment_discard_steps=age,alignment_offset=self.cache_alignment_offset,plan_action_offset=action_offset,temporal_misalignment_steps=actual_age-action_offset,blocking_fallback=waited,returned_actions=result.shape[1],predict_start=predict_start,predict_end=time.perf_counter()-self.origin))
        return result[0] if single else result
    def close(self):
        if self.future is not None:
            plan,stamp,latency,stats=self.future.result();self.completed_stats=stats
        self.pool.shutdown(wait=True)

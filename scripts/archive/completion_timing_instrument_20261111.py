"""Record wall time up to first success without changing policy or env steps."""
def instrument(src):
    replacements={
      'details=[];initial=[];chunk_times=[];update_sizes=[];':'details=[];initial=[];chunk_times=[];update_sizes=[];completion_records=[];',
      'obs=env.reset();initial.append(obs[:nactive].copy());measured.reset();done=False;step=0':'obs=env.reset();initial.append(obs[:nactive].copy());measured.reset();done=False;step=0;timeline=[]',
      'step+=action.shape[1]':'step+=action.shape[1];timeline.append((step,time.perf_counter()-t0))',
      'chunk_times.append(time.perf_counter()-t0)':"""for slot,r in enumerate(rewards):
                rr=np.asarray(r);success_step=None
                if TASK=='blockpush':
                    seen=set();accum=0.
                    for control,value in enumerate(rr,1):
                        if float(value) not in seen:seen.add(float(value));accum+=float(value)
                        if accum>.9:success_step=control;break
                else:
                    hits=np.flatnonzero(rr>=1.)
                    if len(hits):success_step=int(hits[0])+1
                elapsed=next((elapsed for control,elapsed in timeline if success_step is not None and control>=success_step),None)
                completion_records.append({'seed':a.seed+batch_start+slot,'success_control_step':success_step,'elapsed_to_success_seconds':elapsed,'censored_full_horizon_seconds':timeline[-1][1]})
            chunk_times.append(time.perf_counter()-t0)""",
      "dump(out/'summary.json',summary);":"dump(out/'completion_timing.json',{'batch':a.batch,'semantics':'elapsed wall time in shared simulation batch to first success; resolution is action chunk; failures have null completion time and are censored at full horizon','episodes':completion_records});dump(out/'summary.json',summary);"
    }
    for old,new in replacements.items():assert src.count(old)==1,(old,src.count(old));src=src.replace(old,new)
    return src

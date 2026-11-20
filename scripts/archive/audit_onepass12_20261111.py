"""Recompute scores from raw rewards and distinguish old/new timing evidence."""
import hashlib,json
from pathlib import Path
import numpy as np
BASE=Path('/mnt/d/CPS-runtime/runs');ROOT=BASE/'onepass_groupgain12_20261111';OLD=BASE/'reuse_confirmation_20261110'
TASKS=['pusht','blockpush','lift','can','square','tool_hang','transport']
def read(p):return json.loads(p.read_text())
def audit(sub):
    s=read(sub/'summary.json');meta=read(sub/'metadata.json');ep=read(sub/'episode_details.json');calls=read(sub/'calls.json')
    assert s['complete'] and s['n']==len(ep) and meta['inference_seed']==42 and s['index']==0
    assert [x['seed'] for x in ep]==list(range(s['seed_start'],s['seed_start']+s['n']))
    for x in ep:
        score=float(np.unique(x['rewards']).sum()) if s['task']=='blockpush' else float(max(x['rewards']))
        assert abs(score-x['score'])<1e-12 and x['success']==(score>.9 if s['task']=='blockpush' else score>=1)
        assert x['steps']==len(x['rewards'])<=s['max_steps']
    assert s['successes']==sum(x['success'] for x in ep)
    assert abs(s['mean_score']-np.mean([x['score'] for x in ep]))<1e-12
    assert s['denoiser_calls']==sum(c['nfe'] for c in calls)
    parity=read(sub/'graph_parity.json');assert parity['exact_output_equal'] and parity['exact_rng_consumption_equal']
    return {'successes':s['successes'],'n':s['n'],'success_rate':s['success_rate'],'mean_score':s['mean_score'],
      'seed_start':s['seed_start'],'batch':s['batch'],'max_steps':s['max_steps'],
      'full_evaluation_seconds_including_close':s['wall_seconds'],'rollout_seconds_excluding_setup_close':sum(s['chunk_wall_seconds']),
      'denoiser_calls':s['denoiser_calls'],'source':str(sub),'checkpoint':meta['source']['checkpoint_target'],
      'small_model_sha256':meta['student_sha256'],'raw_rewards_audited':True,'first_chunk_seconds':s['chunk_wall_seconds'][0]}
def paired(dirs):
    rows={k:audit(v) for k,v in dirs.items()};first=next(iter(dirs.values()));init=np.load(first/'initial_observations.npz')['obs']
    tol=2e-6 if rows[next(iter(rows))]['source'].find('blockpush')>=0 else 0
    err=max(float(np.abs(np.load(d/'initial_observations.npz')['obs']-init).max()) for d in dirs.values());assert err<=tol
    assert len({(r['seed_start'],r['n'],r['batch'],r['max_steps'],r['checkpoint']) for r in rows.values()})==1
    return {'methods':rows,'initial_observation_max_difference':err,'same_checkpoint':True}
def main():
    result={'tasks':{},'pending':[],'timing_note':'Historical50 baseline wall times are retained as provenance, not used for speedup. Fresh matched10 timing below is fixed-horizon batch throughput, not single successful-task finish time.'}
    for task in TASKS:
        sub=ROOT/task/'new12' if task!='blockpush' else BASE/'onepass_gain12_20261111/blockpush/cohort13'
        if not (sub/'metadata.json').exists():result['pending'].append(task);continue
        dirs={'dp':OLD/task/'dp','rti':OLD/task/'rti','reuse10':OLD/task/'student','old_reuse12':BASE/'reuse_r12_all_state_20261110'/task/'eval50','onepass12':sub}
        item=paired(dirs);item['deltas_vs_dp']={'successes':item['methods']['onepass12']['successes']-item['methods']['dp']['successes'],
          'mean_score':item['methods']['onepass12']['mean_score']-item['methods']['dp']['mean_score']}
        timingdirs={k:ROOT/task/f'timing10_{k}' for k in ['dp','rti','student']}
        if all((p/'metadata.json').exists() for p in timingdirs.values()):
            item['fresh_paired10_timing']=paired(timingdirs)
            tt=item['fresh_paired10_timing']['methods'];item['fresh_paired10_reduction_pct']={k:100*(1-tt['student']['rollout_seconds_excluding_setup_close']/tt[k]['rollout_seconds_excluding_setup_close']) for k in ['dp','rti']}
        result['tasks'][task]=item
    conf=BASE/'confirm_onepass_gain12_20261111/blockpush'
    result['blockpush_independent17M']=paired({k:conf/k for k in ['student','dp','base_only','rti']})
    result['blockpush_independent17M']['interpretation']='Learned gain is worse than fixed gain on this confirmation cohort. Do not attribute the whole-method benefit to the learned gain.'
    (ROOT/'audited_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'tasks':{k:{m:(r['successes'],round(r['mean_score'],4)) for m,r in v['methods'].items()} for k,v in result['tasks'].items()},'pending':result['pending']},indent=2))
if __name__=='__main__':main()

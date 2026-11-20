"""Audit reward-level scores, pairing, compute counts, and fresh timing."""
import json,hashlib
from pathlib import Path
import numpy as np
from audit_onepass12_20261111 import audit,paired
BASE=Path('/mnt/d/CPS-runtime/runs');ROOT=BASE/'score_residual_adapter12_20261111'
TASKS=['pusht','blockpush','lift','can','square','tool_hang','transport']
def read(p):return json.loads(p.read_text())
def completion_pair(student,baseline):
    s={x['seed']:x for x in read(student/'completion_timing.json')['episodes']}
    b={x['seed']:x for x in read(baseline/'completion_timing.json')['episodes']}
    common=[k for k in s if k in b and s[k]['elapsed_to_success_seconds'] is not None and b[k]['elapsed_to_success_seconds'] is not None]
    if not common:return {'both_succeed_n':0}
    st=np.array([s[k]['elapsed_to_success_seconds'] for k in common]);bt=np.array([b[k]['elapsed_to_success_seconds'] for k in common])
    return {'both_succeed_n':len(common),'seeds':common,'student_mean_seconds':float(st.mean()),'baseline_mean_seconds':float(bt.mean()),
      'mean_reduction_pct':float(100*(1-st.mean()/bt.mean())),'student_faster_n':int((st<bt).sum()),
      'scope':'same jointly successful scenes, elapsed within shared batch; conditional subset, not all-scene success-adjusted time'}
def main():
    result={'tasks':{},'pending':[],'score_cohort':'weight0, seeds13000000..13000049; iterative development cohort',
      'timing_semantics':'fresh matched10 full-horizon batch elapsed excluding setup/close; separate first-success comparison on both-successful scenes',
      'historical50_timing':'retained as raw evidence, never used to calculate speedup',
      'method':'DP100 every12 controls; frozen existing corrector plus trained temporal vector adapter; one frozen U-Net pass per intermediate2 controls'}
    for task in TASKS:
        sub=ROOT/task/'new12'
        if not (sub/'metadata.json').exists():result['pending'].append(task);continue
        dirs={'dp':BASE/'reuse_confirmation_20261110'/task/'dp','rti':BASE/'reuse_confirmation_20261110'/task/'rti',
          'reuse10':BASE/'reuse_confirmation_20261110'/task/'student','old12':BASE/'reuse_r12_all_state_20261110'/task/'eval50','adapter12':sub}
        item=paired(dirs);ss=item['methods']['adapter12'];dp=item['methods']['dp']
        item['delta_vs_dp']={'successes':ss['successes']-dp['successes'],'score':ss['mean_score']-dp['mean_score']}
        calls=read(sub/'calls.json');assert all(c['nfe'] in [1,100] for c in calls)
        item['call_breakdown']={str(n):sum(c['nfe']==n for c in calls) for n in [1,100]}
        tr=read(ROOT/task/'train0/training.json');item['training']={k:tr[k] for k in ['initial_legacy_validation_loss','best_validation_loss','best_epoch','train_samples','validation_samples','new_parameters','training_age_min','training_age_max']}
        tt={k:ROOT/task/f'timing10_{k}' for k in ['dp','rti','student']}
        if (ROOT/task/'timing10_reuse10/metadata.json').exists():tt['reuse10']=ROOT/task/'timing10_reuse10'
        if all((p/'metadata.json').exists() for p in tt.values()):
            item['fresh_timing10']=paired(tt);mm=item['fresh_timing10']['methods']
            item['fresh_time_reduction_pct']={k:100*(1-mm['student']['rollout_seconds_excluding_setup_close']/mm[k]['rollout_seconds_excluding_setup_close']) for k in tt if k!='student'}
            item['time_to_first_success']={k:completion_pair(tt['student'],tt[k]) for k in tt if k!='student'}
        lat={k:ROOT/task/'batch1_latency'/k/'summary.json' for k in ['dp','rti','student']}
        if (ROOT/task/'batch1_latency/reuse10/summary.json').exists():lat['reuse10']=ROOT/task/'batch1_latency/reuse10/summary.json'
        if all(p.exists() for p in lat.values()):
            item['batch1_latency']={k:read(p) for k,p in lat.items()}
            assert len({v['timeline_sha256'] for v in item['batch1_latency'].values()})==1
        result['tasks'][task]=item
    (ROOT/'audited_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'tasks':{k:{m:[v['successes'],v['mean_score']] for m,v in x['methods'].items()} for k,x in result['tasks'].items()},'pending':result['pending']},indent=2))
if __name__=='__main__':main()

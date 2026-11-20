"""Evidence-backed selected-method table; explicit reuse of unchanged paths."""
import hashlib,json
from pathlib import Path
import numpy as np
from audit_onepass12_20261111 import paired
from audit_score_adapter12_20261111 import completion_pair
BASE=Path('/mnt/d/CPS-runtime/runs');ROOT=BASE/'horizon_gated_adapter12_20261111'
TASKS=['pusht','blockpush','lift','can','square','tool_hang','transport']
def read(p):return json.loads(p.read_text())
def main():
    protocol=read(ROOT/'selected_protocol.json');result={'protocol':protocol,'tasks':{},'pending_timing':[],
       'scores':'one public weight per task,50 matched initial scenes; iterative development cohort, not3weightsx50',
       'time_measure':'fresh matched10 full-horizon batch wall time excluding policy/environment construction and close; all fullDP and localcalls included',
       'round_measure':'batch1,shared held-out160-control observation timeline,six warmupcalls,CUDA synchronized; per-round actioncounts differ',
       'historical50_wall':'stored for provenance only; not used for speedup calculations'}
    table=[]
    for task in TASKS:
        ours=Path(protocol['score_sources'][task]);dirs={'dp':BASE/'reuse_confirmation_20261110'/task/'dp','rti':BASE/'reuse_confirmation_20261110'/task/'rti',
          'reuse10':BASE/'reuse_confirmation_20261110'/task/'student','old12':BASE/'reuse_r12_all_state_20261110'/task/'eval50','new12':ours}
        item=paired(dirs);assert item['methods']['new12']['small_model_sha256']==protocol['model_sha256'][task]
        assert hashlib.sha256((ROOT/task/'train0/student.pt').read_bytes()).hexdigest()==protocol['model_sha256'][task]
        calls=read(ours/'calls.json');assert all(c['nfe'] in [1,100] for c in calls)
        item['controller_branch']='learned short-horizon gate' if task=='blockpush' else 'unchanged temporal vector adapter'
        item['score_file_reused']=task!='blockpush'
        item['deltas']={k:{'successes':item['methods']['new12']['successes']-item['methods'][k]['successes'],
          'score':item['methods']['new12']['mean_score']-item['methods'][k]['mean_score']} for k in ['dp','rti','reuse10','old12']}
        tt={k:ROOT/task/f'timing10_{k}' for k in ['dp','rti','student','reuse10']}
        if all((p/'metadata.json').exists() for p in tt.values()):
            item['fresh_timing10']=paired(tt);rows=item['fresh_timing10']['methods']
            item['full_horizon_time_reduction_pct']={k:100*(1-rows['student']['rollout_seconds_excluding_setup_close']/rows[k]['rollout_seconds_excluding_setup_close']) for k in ['dp','rti','reuse10']}
            item['first_success_on_common_successful_scenes']={k:completion_pair(tt['student'],tt[k]) for k in ['dp','rti','reuse10']}
            full_ms={k:float(np.mean([x['ms'] for x in read(p/'calls.json') if x['nfe']==100])) for k,p in tt.items() if k!='rti'}
            item['full_DP_refresh_ms_by_method']=full_ms;item['student_full_refresh_ratio_to_dp']=full_ms['student']/full_ms['dp']
        else:result['pending_timing'].append(task)
        lat={k:ROOT/task/'batch1_latency'/k/'summary.json' for k in ['dp','rti','student','reuse10']}
        if all(p.exists() for p in lat.values()):
            item['latency']={k:read(p) for k,p in lat.items()};assert len({v['timeline_sha256'] for v in item['latency'].values()})==1
        result['tasks'][task]=item
        row={'task':task,'branch':item['controller_branch']}
        for method,values in item['methods'].items():row[method+'_successes']=values['successes'];row[method+'_score']=values['mean_score']
        if 'fresh_timing10' in item:
            for method,values in item['fresh_timing10']['methods'].items():row[method+'_fresh10_seconds']=values['rollout_seconds_excluding_setup_close']
            row.update({'faster_than_'+k+'_pct':v for k,v in item['full_horizon_time_reduction_pct'].items()})
        if 'latency' in item:
            for method,values in item['latency'].items():
                row[method+'_mean_round_ms']=values['groups']['all']['mean_ms'];row[method+'_amortized_control_ms']=values['amortized_ms_per_control_step'];row[method+'_controls_per_round']=values['action_steps_per_round']
        table.append(row)
    (ROOT/'audited_results.json').write_text(json.dumps(result,indent=2));(ROOT/'comparison_table.json').write_text(json.dumps(table,indent=2))
    print(json.dumps({'table':table,'pending_timing':result['pending_timing']},indent=2))
if __name__=='__main__':main()

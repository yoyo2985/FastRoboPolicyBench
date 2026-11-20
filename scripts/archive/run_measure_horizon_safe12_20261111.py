"""Freeze the horizon-dispatched controller and measure all4 methods serially."""
import hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).parent;BASE=Path('/mnt/d/CPS-runtime/runs/onpolicy_score_adapter12_20261111');ROOT=Path('/mnt/d/CPS-runtime/runs/horizon_gated_adapter12_20261111')
TASKS=['blockpush','pusht','square','transport','tool_hang','lift','can']
while True:
    p=BASE/'progress.json';state=json.loads(p.read_text()) if p.exists() else {}
    if state.get('status')=='all_tasks_complete':break
    if state.get('status')=='failed':raise RuntimeError(state)
    time.sleep(5)
short=json.loads((ROOT/'blockpush/new12/summary.json').read_text())
assert short['successes']>=7 and short['mean_score']>=.259, 'Short-plan candidate still requires revision'
sources={};models={}
for task in TASKS:
    if task=='blockpush':sources[task]=str(ROOT/task/'new12')
    else:
        sources[task]=str(BASE/task/'new12');out=ROOT/task/'train0';out.mkdir(parents=True,exist_ok=True)
        for name in ['student.pt','training.json']:
            src=BASE/task/'train0'/name;dst=out/name
            if not dst.exists():shutil.copy2(src,dst)
            assert hashlib.sha256(src.read_bytes()).hexdigest()==hashlib.sha256(dst.read_bytes()).hexdigest()
    models[task]=hashlib.sha256((ROOT/task/'train0/student.pt').read_bytes()).hexdigest()
names=['horizon_gated_adapter12_20261111.py','score_residual_adapter12_20261111.py','onpolicy_score_adapter12_20261111.py','measure_horizon_safe12_20261111.py','plan_transfer_state_20261110.py','completion_timing_instrument_20261111.py']
hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
(ROOT/'selected_protocol.json').write_text(json.dumps({'score_sources':sources,'model_sha256':models,'source_sha256':hashes,
 'dispatch':'future prediction horizon H<12: temporal learned field gate; H>=12: unchanged previously evaluated vector adapter class',
 'evidence':'Long-horizon score files are explicitly reused from identical model/controller runs, not claimed as new rollouts.',
 'quality_cohort':'weight0;50 scenes per state task; initial seeds13000000..13000049',
 'timing':'fresh batch10 full-horizon evaluation forDP100,RTI,new12,old10; separatebatch1 latency; serial GPU jobs',
 'short_branch_parameters':'legacy anchor only usesgain.25/limit.05; gate may use the larger frozen-field correction; new residual bounded.00625'},indent=2))
def telemetry():
    try:
        r=subprocess.run(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=timestamp,temperature.gpu,clocks.sm,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
        return r.stdout.strip() or r.stderr.strip()
    except Exception as e:return repr(e)
for task in TASKS:
    for phase in ['timing10','latency']:
        for method in ['dp','rti','student','reuse10']:
            dst=ROOT/task/(f'timing10_{method}' if phase=='timing10' else f'batch1_latency/{method}')
            done=dst/('metadata.json' if phase=='timing10' else 'summary.json')
            if done.exists():continue
            assert all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
            cmd=[sys.executable,str(HERE/'measure_horizon_safe12_20261111.py'),'--task',task,'--phase',phase,'--method',method]
            (ROOT/'timing_progress.json').write_text(json.dumps({'status':'running','task':task,'phase':phase,'method':method,'command':cmd},indent=2))
            before=telemetry();print('START',task,phase,method,flush=True)
            with (ROOT/f'{task}_{phase}_{method}.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            (ROOT/f'{task}_{phase}_{method}_telemetry.json').write_text(json.dumps({'before':before,'after':telemetry()},indent=2))
            if r.returncode:
                (ROOT/'timing_progress.json').write_text(json.dumps({'status':'failed','task':task,'phase':phase,'method':method,'exit_code':r.returncode},indent=2));sys.exit(r.returncode)
            print('DONE',task,phase,method,flush=True)
(ROOT/'timing_progress.json').write_text(json.dumps({'status':'complete','source_sha256':hashes},indent=2))
subprocess.run([sys.executable,str(HERE/'audit_horizon_safe12_20261111.py')],check=True)

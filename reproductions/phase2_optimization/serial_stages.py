"""One-GPU stage scheduler; every stage keeps its own failure and output log."""
import json, os, signal, subprocess, time
from pathlib import Path

def main():
    root=Path.cwd(); out=root/'runs/phase2_optimization/serial_20261128a'
    out.mkdir(exist_ok=False,parents=True)
    # Existing frozen-Flow queue owns GPU0 until its thirty completed batches.
    deadline=time.monotonic()+7200
    while len(list((root/'runs/phase2_optimization/c1_20261128a').glob('*/statistics/summary.json')))<30:
        if time.monotonic()>deadline:raise TimeoutError('Flow predecessor incomplete; GPU not claimed')
        time.sleep(10)
    stages=[('b2','spacing_sweep.sh'),('modern','modern_sweep.sh'),('b3','b3_queue.sh'),
            ('b4','b4_queue.sh'),('d1','d1_queue.sh'),('d2','d2_queue.sh'),('d3','d3_queue.sh')]
    receipts=[]
    for name,script in stages:
        destination=root/f'runs/phase2_optimization/{name}_full_20261128a'
        destination.mkdir(exist_ok=False)
        env=dict(os.environ,PY='/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python',OUTPUT=str(destination),CUDA_VISIBLE_DEVICES='0',FLOW_CHECKPOINT='runs/acceleration_methods/sweep_20261126b/flow/best.pt')
        start=time.time()
        with (destination/'queue.log').open('x') as log:
            try:
                proc=subprocess.Popen(['bash',str(root/'reproductions/phase2_optimization'/script)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                proc.wait(timeout=10800)
                result=dict(stage=name,returncode=proc.returncode,status='PROCESS_FINISHED' if proc.returncode==0 else 'FAILED',wall_seconds=time.time()-start)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                result=dict(stage=name,status='TIME_LIMIT',wall_seconds=time.time()-start)
        receipts.append(result)
        (out/'stages.json').write_text(json.dumps(receipts,indent=2))
    (out/'queue_finished.json').write_text(json.dumps(dict(status='STAGES_ATTEMPTED',receipts=receipts),indent=2))

if __name__=='__main__':main()

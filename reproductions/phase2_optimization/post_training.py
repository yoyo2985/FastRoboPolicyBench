"""Wait for the controlled training queue, then run E and the D3 regression."""
import json,os,subprocess,time
from pathlib import Path

def main():
    root=Path.cwd();done=root/'runs/phase2_optimization/c_training_20261128b/results.json'
    deadline=time.monotonic()+18000
    while not done.exists():
        if time.monotonic()>deadline:raise TimeoutError('Training did not release GPU')
        time.sleep(10)
    py='/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH='.:third_party/rti-locked')
    commands=[('e_20261128a',[py,'-u','-m','reproductions.phase2_optimization.e_continuation','--checkpoint','checkpoints/cps_repro/pusht-train0-ema.ckpt']),
              ('d3_flow_batch1_retry_20261128a',[py,'-u','-m','reproductions.phase2_optimization.runner','--policy','flow','--checkpoint','runs/acceleration_methods/sweep_20261126b/flow/best.pt','--nfe','10','--batch','1','--episodes','20'])]
    results=[]
    for name,argv in commands:
        output=root/'runs/phase2_optimization'/name
        with (output.with_suffix('.log')).open('x') as log:
            result=subprocess.run(argv+['--output',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(job=name,returncode=result.returncode))
        (root/'runs/phase2_optimization/post_training_status.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()

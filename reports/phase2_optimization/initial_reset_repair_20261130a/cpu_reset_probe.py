"""CPU simulator reset diagnostics only. Run from project root."""
import json,hashlib,random,sys
from pathlib import Path
import numpy as np
from reproductions.evaluation.task_envs import BlockPushStateEnv

def fresh(seed):
    ns=np.random.get_state();rs=random.getstate()
    try:
        e=BlockPushStateEnv();e.seed(seed);obs=e.reset()
        return e,obs
    finally:
        np.random.set_state(ns);random.setstate(rs)

def main():
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
    smoke={}
    for mode in ['reuse_idle','reuse_actions','fresh']:
        e=None;values=[]
        for i in range(6):
            if e is None:e=BlockPushStateEnv()
            e.seed(39113012);values.append(e.reset().tolist())
            if mode=='reuse_actions':
                for k in range(30):e.step(np.array([.3+.2*(k%2),-.2],dtype=np.float32))
            if mode=='fresh':e.close();e=None
        if e is not None:e.close()
        smoke[mode]=values
    (output/'reproduction.json').write_text(json.dumps(smoke,indent=2))
    groups=[]
    for group in range(2):
        records=[]
        for seed in range(39113000,39113050):
            # Deliberately different prior worlds and actions; then destroy them.
            history=BlockPushStateEnv();history.seed(111+group*1000+seed);history.reset()
            for k in range(3+group*4):history.step(np.array([.3+.1*group,-.3+.03*(k%3)],dtype=np.float32))
            history.close()
            before=np.random.get_state();pr=random.getstate()
            e,obs=fresh(seed);e.close()
            after=np.random.get_state()
            assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]
            assert pr==random.getstate()
            records.append(dict(seed=seed,observation=obs.tolist(),sha256=hashlib.sha256(obs.tobytes()).hexdigest()))
        groups.append(records)
    differences=[]
    for a,b in zip(*groups):
        x=np.array(a['observation'],np.float32);y=np.array(b['observation'],np.float32)
        if not np.array_equal(x,y):differences.append(dict(seed=a['seed'],dimensions=np.flatnonzero(x!=y).tolist(),max_abs=float(np.max(np.abs(x-y)))))
    result=dict(status='VERIFIED' if not differences else 'FAILED',scope='CPU fresh environment 50 preregistered seeds across two different prior histories; no policy or GPU',groups=groups,differences=differences,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'hard_rebuild_50seed.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(status=result['status'],seeds_per_group=50,differences=differences,source_sha256=result['source_sha256'])))
    assert not differences
if __name__=='__main__':main()

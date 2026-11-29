"""Per-seed observation/action trace; observation equality is not full-state equality."""
import hashlib,json
from pathlib import Path
import numpy as np

class TraceEnv:
    def __init__(self,env):self.env=env;self.records={};self.current_seed=None
    def seed(self,seed):self.current_seed=int(seed);return self.env.seed(seed)
    def reset(self):
        if self.current_seed is None:raise ValueError('Seed before reset')
        if self.current_seed in self.records:raise ValueError('Duplicate seed in TraceEnv')
        obs=self.env.reset();self.records[self.current_seed]=dict(states=[np.asarray(obs).copy()],actions=[],rewards=[],terminations=[])
        return obs
    def step(self,action):
        obs,reward,done,info=self.env.step(action);r=self.records[self.current_seed]
        r['states'].append(np.asarray(obs).copy());r['actions'].append(np.asarray(action).copy());r['rewards'].append(reward);r['terminations'].append(done)
        return obs,reward,done,info
    def close(self):return self.env.close()

def export_traces(envs,output):
    output=Path(output);data={};initial=[];index=[];seen=set()
    for env in envs:
        for seed,record in sorted(env.records.items()):
            if seed in seen:raise ValueError('Duplicate seed across trace slots')
            seen.add(seed)
            for key,values in record.items():data[f'seed_{seed}_{key}']=np.asarray(values)
            obs=data[f'seed_{seed}_states'][0]
            initial.append(dict(seed=seed,shape=list(obs.shape),dtype=str(obs.dtype),initial_observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest(),scope='initial observation only; not complete physical state'))
            index.append(dict(seed=seed,states=len(record['states']),actions=len(record['actions']),rewards=len(record['rewards']),terminations=len(record['terminations']),npz_key_prefix=f'seed_{seed}_'))
    np.savez_compressed(output/'trajectories_by_seed.npz',**data)
    (output/'initial_observations.json').write_text(json.dumps(initial,indent=2));(output/'trajectory_index.json').write_text(json.dumps(index,indent=2))

def smoke():
    import tempfile
    class Fake:
        def seed(self,s):self.s=s
        def reset(self):self.n=0;return np.array([self.s,0],dtype=np.float32)
        def step(self,a):self.n+=1;return np.array([self.s,self.n],dtype=np.float32),float(self.n),self.n==2,{}
        def close(self):pass
    e=TraceEnv(Fake())
    for seed in (1,2):
        e.seed(seed);e.reset();e.step(np.array([seed]));e.step(np.array([seed]))
    with tempfile.TemporaryDirectory() as temp:
        export_traces([e],temp)
        with np.load(Path(temp)/'trajectories_by_seed.npz') as z:
            assert z['seed_1_states'].shape==(3,2) and z['seed_2_actions'].shape==(2,1)
            assert z['seed_1_states'][-1,0]==1 and z['seed_2_states'][0,0]==2
        initial=json.loads((Path(temp)/'initial_observations.json').read_text());assert len(initial)==2 and initial[0]['initial_observation_sha256']!=initial[1]['initial_observation_sha256']
    print('PER_SEED_BOUNDARIES_AND_INITIAL_OBSERVATION_HASHES_PASSED')

if __name__=='__main__':smoke()

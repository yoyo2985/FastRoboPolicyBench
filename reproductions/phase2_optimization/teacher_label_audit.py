"""CPU-only, privileged short-horizon teacher-label audit; zero full episodes."""
import argparse,csv,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from reproductions.phase2_optimization.oracle_candidates import replay

def stratified_indices(source_indices,batch,limit):
    groups=[np.flatnonzero(np.asarray(source_indices)%batch==slot) for slot in range(batch)]
    groups=[g for g in groups if len(g)]
    if limit<1 or not groups:raise ValueError('Positive limit and nonempty source states required')
    quota=[min(len(g),limit//len(groups)+(i<limit%len(groups))) for i,g in enumerate(groups)]
    while sum(quota)<min(limit,len(source_indices)):
        for i,g in enumerate(groups):
            if quota[i]<len(g) and sum(quota)<limit:quota[i]+=1
    return np.asarray(sorted(int(g[j]) for g,q in zip(groups,quota) if q for j in np.linspace(0,len(g)-1,q,dtype=int)),dtype=int)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--labels',type=Path,required=True);p.add_argument('--decisions',type=Path,required=True);p.add_argument('--trajectories',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=40)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);started=time.perf_counter();rows=[]
    (a.output/'request.json').write_text(json.dumps(dict(arguments={k:str(v) for k,v in vars(a).items()},scope='PRIVILEGED_SHORT_HORIZON_LABEL_DIAGNOSTIC',full_evaluation_episodes=0,source_sha256={str(f):sha(f) for f in [a.labels,a.decisions,a.trajectories,Path(__file__)]}),indent=2),encoding='utf-8')
    def save_rows():
        if rows:
            with (a.output/'rows.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    try:
        with np.load(a.labels) as labels,np.load(a.decisions) as decisions,np.load(a.trajectories) as trajectory:
            seeds=decisions['episode_seeds'];observations=decisions['observations'];batch=observations.shape[1]
            if np.any((seeds<28112800)|(seeds>28112819)):raise ValueError('Only registered C3 source development scenes permitted')
            if labels['teacher_actions'].shape[1:]!=(16,2):raise ValueError('Full sixteen-position teacher labels required')
            chosen=stratified_indices(labels['source_indices'],batch,a.limit)
            for label_index in chosen:
                flat=int(labels['source_indices'][label_index]);decision,slot=divmod(flat,batch);t=int(decisions['control_times'][decision]);seed=int(seeds[slot])
                states=trajectory[f'{slot}_states'];actions=trajectory[f'{slot}_actions'];rewards=trajectory[f'{slot}_rewards'];dones=trajectory[f'{slot}_terminations']
                if t>=len(actions) or np.any(dones[:t]):raise ValueError('Label comes from terminated student state')
                if not np.array_equal(observations[decision,slot].astype(np.float32),states[t,:20].astype(np.float32)):raise ValueError('Decision state does not match source trace')
                horizon=min(8,len(actions)-t);prefix_best=float(np.max(rewards[:t])) if t else 0.;prior_reward=float(rewards[t-1]) if t else 0.
                result={};parity=[]
                for name,plan in [('teacher',labels['teacher_actions'][label_index,1:1+horizon]),('student',actions[t:t+horizon])]:
                    env,obs,state_error,reward_error=replay(seed,t,states,actions,rewards,dones)
                    parity.append((state_error,reward_error));branch_rewards=[];contacts=[]
                    try:
                        for action in plan:
                            obs,reward,done,info=env.step(np.asarray(action))
                            branch_rewards.append(float(reward))
                            contact=info.get('n_contacts',getattr(env,'n_contact_points',None))
                            if contact is not None:contacts.append(int(contact))
                            if done:break
                    finally:env.close()
                    result[name]=dict(best=max([prefix_best]+branch_rewards),final=branch_rewards[-1],steps=len(branch_rewards),contacts=max(contacts) if contacts else None)
                    if name=='student' and (len(branch_rewards)!=horizon or not np.allclose(branch_rewards,rewards[t:t+horizon],rtol=0,atol=1e-12)):
                        raise RuntimeError('Student continuation replay rewards differ')
                teacher,student=result['teacher'],result['student']
                rows.append(dict(seed=seed,control_step=t,label_index=int(label_index),source_flat_index=flat,horizon=horizon,teacher_disagreement=float(labels['teacher_disagreement'][label_index]),prefix_best=prefix_best,teacher_best_gain=teacher['best']-prefix_best,student_best_gain=student['best']-prefix_best,teacher_minus_student_best=teacher['best']-student['best'],teacher_final_reward_delta=teacher['final']-prior_reward,student_final_reward_delta=student['final']-prior_reward,teacher_steps=teacher['steps'],student_steps=student['steps'],teacher_privileged_max_contacts=teacher['contacts'],student_privileged_max_contacts=student['contacts'],replay_state_max_abs=max(v[0] for v in parity),replay_reward_max_abs=max(v[1] for v in parity),scope='PRIVILEGED_SHORT_HORIZON_NOT_TEACHER_PERFECTION_PROOF'))
                save_rows()
        differences=np.asarray([r['teacher_minus_student_best'] for r in rows]);teacher_gain=np.asarray([r['teacher_best_gain'] for r in rows]);student_gain=np.asarray([r['student_best_gain'] for r in rows])
        result=dict(status='SHORT_HORIZON_AUDIT_COMPLETE',decision_states=len(rows),truncated_branches=2*len(rows),full_evaluation_episodes=0,environments=len(set(r['seed'] for r in rows)),teacher_positive_progress_fraction=float(np.mean(teacher_gain>1e-12)),student_positive_progress_fraction=float(np.mean(student_gain>1e-12)),teacher_better_fraction=float(np.mean(differences>1e-12)),teacher_worse_fraction=float(np.mean(differences< -1e-12)),teacher_equal_fraction=float(np.mean(np.abs(differences)<=1e-12)),teacher_minus_student_mean=float(differences.mean()),mean_disagreement=float(np.mean([r['teacher_disagreement'] for r in rows])),wall_seconds=time.perf_counter()-started,scope='Extra simulator access; at most eight steps; does not establish long-term task success or perfect teacher labels; not independent evaluation')
        (a.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
    except BaseException as exc:
        save_rows();(a.output/'failure.json').write_text(json.dumps(dict(status='FAILED',error=str(exc),traceback=traceback.format_exc(),full_evaluation_episodes=0),indent=2),encoding='utf-8');raise

if __name__=='__main__':main()

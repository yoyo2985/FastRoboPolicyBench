"""Branch-state restoration parity probe for a Push-T model-predictive ranker."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'third_party/rti-2310c05f85c7eeabce9c31ee961ad0c7aac44fb6'))


def physical_snapshot(env):
    """Capture all non-static rigid-body state needed to fork this simulator."""
    values=[]
    for body in (env.agent, env.block):
        values.append(dict(position=tuple(body.position), velocity=tuple(body.velocity),
                           angle=float(body.angle), angular_velocity=float(body.angular_velocity),
                           force=tuple(body.force), torque=float(body.torque)))
    return dict(bodies=values, damping=float(env.space.damping),
                goal_pose=np.asarray(env.goal_pose).copy(), np_random=env.np_random.bit_generator.state,
                reward_rng=np.random.get_state(),contact_count=int(env.n_contact_points))


def restore_physical(env, snapshot):
    for body, saved in zip((env.agent, env.block), snapshot['bodies'], strict=True):
        body.position=saved['position']; body.velocity=saved['velocity']
        body.angle=saved['angle']; body.angular_velocity=saved['angular_velocity']
        body.force=saved['force']; body.torque=saved['torque']
    env.space.damping=snapshot['damping']; env.goal_pose=snapshot['goal_pose'].copy()
    env.np_random.bit_generator.state=snapshot['np_random']
    np.random.set_state(snapshot['reward_rng'])
    env.space.reindex_shapes_for_body(env.agent); env.space.reindex_shapes_for_body(env.block)
    env.n_contact_points=snapshot['contact_count']


def trace(env, actions):
    obs=[]; rewards=[]; dones=[]; contacts=[]
    for action in actions:
        value, reward, done, info=env.step(np.asarray(action,dtype=np.float32))
        obs.append(np.asarray(value).copy()); rewards.append(float(reward)); dones.append(bool(done))
        contacts.append(int(info.get('n_contacts',0)))
    return dict(obs=np.asarray(obs), rewards=np.asarray(rewards), dones=np.asarray(dones),
                contacts=np.asarray(contacts),snapshot=physical_snapshot(env))


def compare(reference, candidate):
    return dict(obs_max_abs=float(np.max(np.abs(reference['obs']-candidate['obs']))),
                reward_max_abs=float(np.max(np.abs(reference['rewards']-candidate['rewards']))),
                done_equal=bool(np.array_equal(reference['dones'],candidate['dones'])),
                contact_counts_equal=bool(np.array_equal(reference['contacts'],candidate['contacts'])),
                contact_max_abs=int(np.max(np.abs(reference['contacts']-candidate['contacts']))))


def make_env_at(state=None):
    from matplotlib import colormaps
    from diffusion_policy.env.pusht.pusht_env import PushTEnv
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    from diffusion_policy.env.pusht.pymunk_keypoint_manager import PymunkKeypointManager
    colors={name:(np.array(colormaps['tab10'].colors[i])*255).astype(np.uint8) for i,name in enumerate(('block','agent'))}
    manager=PymunkKeypointManager.create_from_pusht_env(PushTEnv(),color_map=colors)
    return PushTKeypointsEnv(legacy=True,keypoint_visible_rate=1.0,agent_keypoints=False,
                             render_size=256,reset_to_state=state,**manager.kwargs)


def run(seed, steps):
    env=make_env_at(); env.seed(seed); env.reset()
    # Drive the agent toward the moving block and stop only after Pymunk reports
    # an actual collision. Distance alone is not evidence of contact.
    contacts=[]
    for i in range(300):
        block=np.asarray(env.block.position,dtype=np.float32)
        _,_,_,info=env.step(block)
        contacts.append(int(info.get('n_contacts',0)))
        if contacts[-1] > 0:
            break
    contact_snapshot=physical_snapshot(env)
    contact_actions=np.tile(np.asarray(contact_snapshot['bodies'][1]['position'],dtype=np.float32),(steps,1))
    contact_ref=trace(env,contact_actions)
    restore_physical(env,contact_snapshot);contact_inplace=trace(env,contact_actions)
    contact_bodies=contact_snapshot['bodies']
    contact_pose=[*contact_bodies[0]['position'],*contact_bodies[1]['position'],contact_bodies[1]['angle']]
    contact_clone=make_env_at(np.asarray(contact_pose,dtype=float));contact_clone.seed(seed);contact_clone.reset()
    restore_physical(contact_clone,contact_snapshot);contact_replayed=trace(contact_clone,contact_actions)
    contact_clone.close()
    live_contact={"snapshot_contact_points":contact_snapshot["contact_count"],
                  "fresh_instance_replay":compare(contact_ref,contact_replayed),
                  "in_place_replay":compare(contact_ref,contact_inplace)}
    restore_physical(env,contact_snapshot)
    # Move the pusher away and snapshot once the contact callback is inactive.
    # This checks whether a public, non-contact simulator snapshot can be cloned
    # reliably; a live-contact snapshot is tested separately above.
    settle_contacts=[]
    for _ in range(80):
        env.step(np.asarray([20.,20.],dtype=np.float32))
        settle_contacts.append(int(env.n_contact_points))
        if settle_contacts[-1] == 0 and np.linalg.norm(np.asarray(env.agent.position)-np.asarray(env.block.position)) > 50:
            break
    base=physical_snapshot(env)
    actions=np.tile(np.asarray(base['bodies'][1]['position'],dtype=np.float32),(steps,1))
    ref=trace(env,actions)
    restore_physical(env,base); inplace=trace(env,actions)
    first=base['bodies']
    pose=[*first[0]['position'],*first[1]['position'],first[1]['angle']]
    restored_env=make_env_at(np.asarray(pose,dtype=float)); restored_env.seed(seed); restored_env.reset()
    restore_physical(restored_env,base); restored=trace(restored_env,actions)
    result={'seed':seed,'steps':steps,'approach_steps':len(contacts),
            'contact_seen_during_approach':bool(contacts and max(contacts)>0),
            'contact_seen_in_non_contact_branch_horizon':bool(np.any(ref['contacts']>0)),
            'contact_count_at_snapshot':base['contact_count'],
            'settle_steps':len(settle_contacts),
            'live_contact_branch':live_contact,
            'contact_count_before':base['contact_count'],
            'branch_state_restore':compare(ref,restored),
            'in_place_restore':compare(ref,inplace)}
    # Current public reset_to_state supports poses only, not velocities: quantify its mismatch.
    fresh=make_env_at(np.asarray(pose,dtype=float)); fresh.seed(seed); fresh.reset()
    reset_trace=trace(fresh,actions)
    result['pose_only_reset']=compare(ref,reset_trace)
    env.close(); fresh.close(); restored_env.close()
    return result


def branch_scores(snapshot, candidates, horizon):
    if snapshot['contact_count'] != 0:
        raise ValueError('Live-contact snapshots are not yet validated for branch scoring')
    scores=[]
    for candidate in candidates:
        bodies=snapshot['bodies']
        pose=[*bodies[0]['position'],*bodies[1]['position'],bodies[1]['angle']]
        env=make_env_at(np.asarray(pose,dtype=float));env.seed(0);env.reset()
        restore_physical(env,snapshot)
        best=0.0
        for action in candidate[:horizon]:
            _,reward,done,_=env.step(action);best=max(best,float(reward))
            if done:break
        scores.append(best);env.close()
    return np.asarray(scores)




if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--seed',type=int,default=27112700); p.add_argument('--steps',type=int,default=12)
    a=p.parse_args(); result=run(a.seed,a.steps)
    def exact(x):return x['obs_max_abs']<1e-6 and x['reward_max_abs']<1e-6 and x['done_equal'] and x['contact_counts_equal']
    result['non_contact_snapshot_status']='VERIFIED' if exact(result['branch_state_restore']) else 'FAILED'
    result['live_contact_branch']['status']='VERIFIED' if exact(result['live_contact_branch']['fresh_instance_replay']) else 'FAILED'
    result['status']='VERIFIED' if result['non_contact_snapshot_status']=='VERIFIED' and result['live_contact_branch']['status']=='VERIFIED' else ('PARTIAL' if result['non_contact_snapshot_status']=='VERIFIED' else 'FAILED')
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); print(json.dumps(result,indent=2))

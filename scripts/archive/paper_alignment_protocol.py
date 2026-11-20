"""Fixed reproduction correction and validation, shared by runner and auditor."""
import hashlib
import json
from pathlib import Path
import statistics

CORRECTION_ID = 'state_robomimic_gripper_factor_10'
CONFIGURATION = ('Pinned reproduce-branch policy, scheduler and timestep lists. '
                 'Correct the released state Robomimic RTI gripper factor from 1.0 to 10.0 '
                 'for both clip and scale across all five tasks and three checkpoints. '
                 'Record the correction explicitly and preserve original factor-1 evidence. '
                 'This is a reproduction configuration correction, not an algorithmic innovation.')


def requires_gripper_correction(job):
    return (job['observation'] == 'state' and job['method'] in ['rti_clip', 'rti_scale']
            and job['task'] in ['lift', 'can', 'square', 'tool_hang', 'transport'])


def correction_record():
    return {'id': CORRECTION_ID, 'parameter': 'policy.factor',
            'official_yaml_value': 1.0, 'applied_value': 10.0,
            'description': 'Correction of gripper scaling in the released state configuration.',
            'basis': 'Paper III.B.1 scaling example, image YAML factor 10, and paired Lift clip/scale factor-1 versus factor-10 evaluations.',
            'author_confirmation': False, 'algorithmic_innovation': False}


def validate_primary_result(job, directory):
    """Check raw evidence; never rewrite historical results to change their track."""
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text())
    metadata = json.loads((directory / 'metadata.json').read_text())
    logs = json.loads((directory / 'eval_log.json').read_text())
    assert summary['job_id'] == metadata['job']['id'] == job['id']
    assert summary['n'] == metadata['episodes'] == 50 and not metadata['smoke_only']
    scenes = {int(k.rsplit('_', 1)[1]): float(v) for k, v in logs.items()
              if k.startswith('test/sim_max_reward_')}
    seed_start = metadata['original_runner']['test_start_seed']
    assert len(scenes) == 50
    assert sorted(scenes) == list(range(seed_start, seed_start + 50))
    assert abs(statistics.mean(scenes.values()) - summary['mean_score']) < 1e-10
    assert abs(logs['test/mean_score'] - summary['mean_score']) < 1e-10
    assert summary['max_steps'] == metadata['original_runner']['max_steps']
    assert metadata['runner']['n_train'] == metadata['runner']['n_test_vis'] == 0
    assert metadata['runner']['n_train_vis'] == 0 and not metadata['videos_enabled']
    if metadata.get('execution_optimization'):
        proof = json.loads((directory / 'dp_execution_parity.json').read_text())
        assert proof['exact_output_equal'] and proof['exact_rng_consumption_equal']
    if metadata.get('cuda_graph_requested'):
        proof = json.loads((directory / 'cuda_graph_parity.json').read_text())
        if proof['enabled']:
            assert proof['exact_output_equal'] and proof['exact_rng_consumption_equal']
        else:
            assert proof['fallback'] == 'original_eager_forward'
    if requires_gripper_correction(job):
        assert float(summary['gripper_factor']) == float(metadata['policy']['factor']) == 10.0
        if summary['track'] == 'paper_gripper_example_diagnostic':
            assert metadata['track'] == 'paper_gripper_example_diagnostic'
        else:
            assert summary['track'] == 'paper_reproduction_corrected_gripper'
            assert summary['complete_paper_cell_checkpoint']
            assert metadata['configuration_corrections'] == [correction_record()]
    else:
        assert summary['complete_paper_cell_checkpoint']
        assert metadata['no_policy_parameter_overrides']
    return summary


def evidence_hashes(directory):
    return {name: hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
            for name in ['summary.json', 'metadata.json', 'eval_log.json']}

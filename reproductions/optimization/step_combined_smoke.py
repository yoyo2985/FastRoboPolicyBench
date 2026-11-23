"""Verify combined STEP NFE, C slicing, and reset on real demonstration states."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from reproductions.datasets.episodes import load_pusht
from reproductions.optimization.step_policy import load_step


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ('teacher', 'student', 'upstream', 'archive', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(4)
    policy = load_step(a.teacher, a.student, a.upstream, torch.device(a.device), allow_smoke=True)
    obs = load_pusht(a.archive)[0].obs

    def initial():
        policy.reset(1, 42)
        torch.manual_seed(42)
        return policy.predict(obs[0])

    first = initial()
    assert first.shape == (2, 2) and np.isfinite(first).all()
    assert policy.get_stats()['nfe'] == 2
    assert policy.get_stats()['model_forward_calls'] == 3
    policy.observe(obs[1])
    policy.observe(obs[2])
    second = policy.predict(obs[2])
    assert second.shape == (2, 2) and np.isfinite(second).all()
    assert policy.get_stats()['nfe'] == 4
    repeated = initial()
    np.testing.assert_array_equal(first, repeated)
    result = dict(status='VERIFIED', scope='combined functional smoke, not closed-loop quality',
                  device=a.device, torch=torch.__version__, action_shape=list(first.shape),
                  per_decision_nfe=2, per_decision_predictor_calls=1,
                  full_dp100_initialization=False, reset_deterministic=True,
                  history_protocol='past_executed_actions', perturbation=False,
                  closed_loop_tested=False, execution=policy.execution)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

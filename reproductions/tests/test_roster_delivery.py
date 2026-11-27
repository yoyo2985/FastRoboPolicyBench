import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import torch
from reproductions.acceleration_methods.evaluate_roster import evaluation_scope,network_parameters
from reproductions.acceleration_methods.roster_report import build


class RosterTests(unittest.TestCase):
    def test_registered_scope_and_unregistered_seed(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'independent_preregistration.json').write_text(json.dumps(dict(group_seed_starts=[27112600])))
            self.assertEqual(evaluation_scope(root/'baselines/dp',13600000)[0],'observed_development_only')
            self.assertEqual(evaluation_scope(root/'independent/dp/0',27112600)[0],'independent_frozen_test')
            with self.assertRaises(ValueError):evaluation_scope(root/'independent/dp/0',13600000)

    def test_parameters_count_unique_network_weights(self):
        shared=torch.nn.Linear(2,3)
        policy=SimpleNamespace(dp=SimpleNamespace(model=shared),policy=SimpleNamespace(net=shared))
        self.assertEqual(network_parameters(policy),9)

    def test_missing_methods_have_no_fabricated_performance(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)/'runs';directory=root/'mf_c8_nfe1/statistics';directory.mkdir(parents=True)
            (directory/'summary.json').write_text(json.dumps(dict(method='mf-1',status='DONE',
                episodes=2,success_count=1,success_rate=.5,mean_score=.75,rollout_batch=2,action_chunk=8,
                evaluation_wall_seconds=1.,original_dp_unet_calls=0,online_teacher_calls=0)))
            (directory/'episodes.json').write_text(json.dumps([
                dict(seed=1,success=True,score=1.,steps=8),dict(seed=2,success=False,score=.5,steps=8)]))
            (directory/'calls.csv').write_text('prediction_ms,actions_executed,nfe\n10,16,1\n')
            tables=build(root,Path(folder)/'report')
            actual=tables['benchmark_metrics'][0]
            self.assertEqual(actual['model_ms_control'],10/16)
            self.assertEqual(actual['original_dp_unet_calls'],0)
            self.assertEqual(tables['calls'][0]['run_id'],'mf_c8_nfe1')
            self.assertEqual(tables['calls'][0]['prediction_ms'],'10')
            missing=next(r for r in tables['benchmark_metrics'] if r['method']=='OneDP')
            self.assertEqual(missing['status'],'NOT_AVAILABLE')
            self.assertNotIn('success_rate',missing)


if __name__=='__main__':unittest.main()

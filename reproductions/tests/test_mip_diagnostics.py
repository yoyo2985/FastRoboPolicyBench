import ast
from pathlib import Path
import unittest
import numpy as np
import torch
from reproductions.acceleration_methods.diagnose_mip_data import official_control_times, matched_overlap
from reproductions.acceleration_methods.diagnose_mip_stages import window_error


class DiagnosticTests(unittest.TestCase):
    def test_padding_times_match_actual_author_index_function(self):
        root=Path('third_party/mip-9f28318')
        if not root.exists(): self.skipTest('Author clone unavailable')
        tree=ast.parse((root/'mip/dataset_utils.py').read_text(encoding='utf-8'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='create_indices')
        node.decorator_list=[]
        namespace={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'<author indices>','exec'),namespace)
        for length in (12,16,31,100):
            indices=namespace['create_indices'](np.array([length]),16,1,7)
            starts=indices[:,0]-indices[:,2]+1
            np.testing.assert_array_equal(starts,official_control_times(length))
            self.assertEqual(length-len(starts),7)

    def test_metric_ignores_padding_and_uses_execution_positions(self):
        pred=torch.zeros(1,16,2);target=pred.clone();mask=torch.ones(1,16,dtype=torch.bool)
        pred[:,0]=100;pred[:,1:3]=2;mask[:,0]=False
        torch.testing.assert_close(window_error(pred,target,mask,1,3),torch.tensor([4.]))
        self.assertAlmostEqual(window_error(pred,target,mask).item(),8/15,places=6)

    def test_continuity_compares_same_absolute_action_times(self):
        for chunk in (2,8):
            plans=np.asarray([np.repeat(np.arange(t-1,t+15)[:,None],2,axis=1)
                              for t in range(0,40,chunk)],dtype=float)
            self.assertEqual(max(matched_overlap(plans,chunk)),0.)
            plans[-1,1:8]+=5
            self.assertGreater(max(matched_overlap(plans,chunk)),0.)


if __name__=='__main__':unittest.main()

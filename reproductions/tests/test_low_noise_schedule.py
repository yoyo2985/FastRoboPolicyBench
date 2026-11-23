import unittest
import torch
from diffusers import DDIMScheduler
from reproductions.optimization.step_policy import install_low_noise_schedule


class ScheduleTests(unittest.TestCase):
    def test_transitions_match_final_grid_steps_without_changing_alphas(self):
        for calls in (2,4):
            s=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2')
            reference=DDIMScheduler.from_config(s.config)
            alphas=s.alphas_cumprod.clone()
            install_low_noise_schedule(s);s.set_timesteps(calls);reference.set_timesteps(10)
            self.assertEqual(s.timesteps.tolist(),([10,0] if calls==2 else [30,20,10,0]))
            self.assertEqual(s.num_inference_steps,10)
            torch.testing.assert_close(alphas,s.alphas_cumprod,rtol=0,atol=0)
            x=torch.ones(1,16,2)*.2
            for t in s.timesteps:
                a=s.step(x*.1,t,x).prev_sample
                b=reference.step(x*.1,t,x).prev_sample
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                x=a

    def test_unreviewed_budget_is_rejected(self):
        s=DDIMScheduler(num_train_timesteps=100);install_low_noise_schedule(s)
        with self.assertRaises(ValueError):s.set_timesteps(3)


if __name__=='__main__':unittest.main()

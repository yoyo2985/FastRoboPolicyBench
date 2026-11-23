# Initialization/noise diagnosis — PARTIAL

Predictor MSE0.032689; noisy2/noisy4 MSE0.588663/0.989549; after diffusion STEP2/4 MSE0.015089/0.012576; random DDIM2/4 MSE0.026909/0.013458. Executed-slot MSE STEP2=0.005616 vs DDIM2=0.014097, STEP4=0.003826 vs DDIM4=0.004286.

Noise increases immediate expert MSE, but subsequent denoising more than recovers it on these expert states. Therefore immediate noise corruption alone is not evidence of final degradation. Warm-start has an offline benefit at2 NFE, a smaller one at4 NFE; closed-loop benefit remains unproven. Four-step schedules change both initial noise and intermediate refinement, so their difference cannot be attributed solely to more calls.

The same joint action/observation Gaussian stream is reset before each paired variant, with inpainting restored by the published sampler. Comparisons use action indices1:3. Seeds are reset per32-window batch. No low-noise scheduler was added; no arbitrary alpha modification. No claim about full recovery of predictor information is made from expert MSE alone.


Scope: 512 evenly selected held-out expert-state windows from the fixed episode split, noise seeds42/43, batch32, RTX3090. Equal window averaging of valid-slot MSE; this is not identical to globally element-weighted training validation. Existing 70 closed-loop records retained. No new training or independent test was run.

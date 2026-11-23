# Predictor diagnostics — PARTIAL

Checkpoint SHA256 7a78c0971403ad60cb6df8f04726983209d959ea2d95e56c68a9f3100c610994 reverified on server. No historical output overwritten.

|method|all normalized MSE|executed slots1:3 MSE|slots3:5 MSE|far MSE|physical MSE (pixel squared)|
|---|---:|---:|---:|---:|---:|
|ddim2|0.026909|0.014097|0.021042|0.033190|1633.593|
|ddim4|0.013458|0.004286|0.008501|0.017851|816.196|
|noisy2|0.588663|0.639347|0.555389|0.573820|35682.679|
|noisy4|0.989549|1.086421|0.944976|0.959018|59997.495|
|predictor|0.032689|0.015065|0.018705|0.041371|1980.403|
|step2|0.015089|0.005616|0.009990|0.019733|915.669|
|step4|0.012576|0.003826|0.007710|0.016777|762.697|


Scope: 512 evenly selected held-out expert-state windows from the fixed episode split, noise seeds42/43, batch32, RTX3090. Equal window averaging of valid-slot MSE; this is not identical to globally element-weighted training validation. Existing 70 closed-loop records retained. No new training or independent test was run.

VERIFIED: expert-window per-dimension and horizon errors (CSV). PARTIAL: predictor diagnosis. NOT_STARTED: teacher-candidate comparison, adjacent-plan continuity, amplitude strata, mean-collapse test, student-state distribution diagnosis. Existing closed-loop records contain rewards/calls but no observation traces sufficient for the latter; no student-state claim is inferred. MSE to a single demonstration does not establish action correctness in multimodal states.

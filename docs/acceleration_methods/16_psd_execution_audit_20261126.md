# PSD execution audit — 2026-11-26

Status: VERIFIED for the source statements below; PARTIAL for mathematical interpretation; NOT_STARTED for a new PSD training run. This audit did not train or modify the author implementation. Locked author revision: `9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4`, local `third_party/mip-9f28318`.

## Training objective and gradient ownership

The [official PSD loss](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/losses.py#L342-L415) combines ordinary flow matching and progressive self-distillation. It samples Gaussian action noise, interpolates it with demonstration actions, and trains velocity against the interpolant derivative. It then samples `s <= u <= t`, evaluates one long jump and two shorter jumps with the **same live network**. No DP/EDM checkpoint or external teacher is required.

The target branches explicitly have **no stop-gradient**. The loss backpropagates through both target velocities and through the intermediate `xsu`; replacing the target with an EMA model, `detach()`, or `no_grad()` changes this implementation. One encoder evaluation and four action-network evaluations occur per training loss: one flow-matching call plus three PSD calls. This count is not the inference NFE. The [agent update](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/agent.py#L217-L252) calls backward once, clips the joint encoder/network gradients, applies AdamW and then updates EMA. Detached CUDA-graph copies belong to inference, not the loss target.

## Important source-level composition ambiguity

VERIFIED source: `u=s+h*(t-s)`, but `teacher=(1-h)*f_xsu+h*f_xut`. The [map definition](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/flow_map.py#L26-L55) is `map(s,t,x)=x+(t-s)*f(s,t,x)`.

VERIFIED algebraic identity under the stated map definition: the actual composed displacement divided by `t-s` is `h*f_xsu+(1-h)*f_xut`, with the opposite weights. The implemented expression agrees at `h=0.5`, but generally is not the velocity of the composed map. Algorithmic intent is UNKNOWN: this audit found no author explanation establishing whether this inverse weighting is deliberate, and does not classify it as a bug. It is not evidence that PSD must fail. Do not silently swap the weights and label the result an unchanged author reproduction. The first source-faithful budget should preserve and disclose it; any swap requires its own configuration, result tag and comparison. A unit test can separately characterize the author expression and the exact map-composition identity.

## Delta-time curriculum and learning rate

[Official YAML](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/examples/configs/optimization/default.yaml) uses `warmup_ratio=0.2`, `rampup_ratio=0.5`, `min_value=0`, `max_value=1`. [Scheduler](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/scheduler.py#L8-L40) is a delta-time curriculum, **not learning-rate warmup**. It holds delta at zero, ramps linearly, then holds one. PSD clips `s=max(s,t-delta_t)`, hence `0 <= t-s <= delta_t`.

For a frozen 10,000-update schedule: indices 0–1999 have delta zero; 2000–6999 ramp from zero toward one; 7000 onward have one. At index 3000 delta is 0.2. For a separately frozen 3000-update schedule the boundaries are 600 and 2100. A 1800-second cutoff must not retrospectively rescale the curriculum. A 3000-step prefix of a 10,000-step schedule has had very little long-jump training and cannot be called converged one-step PSD. During delta-zero warmup all PSD time points coincide; with deterministic ChiUNet/dropout zero its PSD discrepancy is mathematically zero, leaving flow matching. Report both components and actual terminal delta.

The [training script](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/examples/train_pusht.py#L50-L120) separately applies cosine LR with `T_max=gradient_steps`, stepping after optimizer updates. Preserve the selected horizon across checkpoints. Dataclass defaults differ from YAML: `loss_scale=100` versus **0.1** and warmup 0 versus **0.2**. Instantiate an explicit resolved configuration; otherwise a 1000-fold loss-scale change is possible. `l2` sums squared error across action dimensions then averages remaining dimensions, rather than elementwise MSE.

## Inference and network fairness

[Sampler](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/samplers.py#L67-L103) uses a uniform `[0,1]` partition and one map/network call per step. PSD-1/3/9 are respectively 1/3/9 action-network calls plus one encoder evaluation; no online original DP U-Net, DP-100 refresh or external teacher. YAML initializes with zeros (`sample_mode=zero`); stochastic mode draws fresh Gaussian noise. The passed `act_0` supplies shape/device, not an initial plan: the sampler overwrites its values. It must not be presented as old-plan warm-start.

VERIFIED architectural compatibility: `get_network(network_config, task_config)` is independent of loss type; PSD and MIP can use exactly the same ChiUNet and encoder. Use the same resolved ChiUNet20D configuration, initialization seed, observation representation and normalizer; assert equal parameter names/shapes/counts and hash the configuration. Official ChiUNet requires a power-of-two horizon (16 is valid), separate source/target time embeddings, and flattening of observation history for global conditioning. Do not disable one time embedding for PSD. Same architecture does not mean equal training compute: PSD performs four network calls per update, whereas inference budgets must also be reported separately.

## Frozen short-run requirements

Use the parent experiment's matched protocol: horizon16, observation history2, keypoint20D (not the distinct five-dimensional state task), padding before1/after7, the same 185/21 trajectory split and existing EMA normalizer. Verify action slicing starts at index1 in the existing evaluator; keep C2/C8 as separate comparisons. These matched choices are a project adaptation, not a claim that every author default is unchanged.

Freeze before execution: `loss_type=psd`, linear interpolant, YAML-equivalent loss scale0.1/L2, LR1e-4, AdamW weight decay1e-5, clipping10, EMA0.995, warmup0.2/ramp0.5, zero-init inference, identical MIP ChiUNet20D, and an explicit common batch size fitting the four-branch backward graph. The official batch1024 is not mandatory on a single3090; a changed batch is recorded and applied to matched runs. Use eager first; CUDA graph/compile setup and warmup costs need separate measurement. Cap the one fresh run at 10,000 updates or 1800 seconds, whichever first; do not restart or extend it invisibly.

Save initial/final/periodic model and EMA weights, optimizer, cosine scheduler, all RNG states, data-order state if available, update index, delta schedule horizon, resolved config/hash, data/split hashes, elapsed loop time and peak memory. Log `flow_loss`, `psd_term`, total loss, gradient norm, LR, delta and validation prefix errors. The stock agent discards component `_info` in its returned update dictionary; instrumentation is needed to retain those values without modifying their computation. Any incomplete data/RNG restoration must be labeled non-exact resume.

Required preflight: finite loss/gradients; checkpoint round-trip; forward hooks proving four training calls and one inference call for PSD1; explicit target-gradient check; delta boundary tests; action shape/normalization/index tests. A random network passing these checks is a functional smoke only, not a usable policy. Final closed-loop claims require the frozen batch10 evaluator and per-scenario records, keeping video runs and timing runs distinct.

## Reproducible read-only audit commands

From `E:/CPS/rti-dp-reproduction`:

```powershell
Get-Content third_party/mip-9f28318/mip/losses.py | Select-Object -Skip 341 -First 77
Get-Content third_party/mip-9f28318/mip/flow_map.py -TotalCount 58
Get-Content third_party/mip-9f28318/mip/scheduler.py
Get-Content third_party/mip-9f28318/examples/configs/optimization/default.yaml
Get-Content third_party/mip-9f28318/mip/samplers.py | Select-Object -Skip 66 -First 38
Get-Content third_party/mip-9f28318/examples/train_pusht.py | Select-Object -Skip 49 -First 72
```

This document authorizes no additional training and reports no new performance numbers. The parent owns the concrete matched-run command and its resource budget.

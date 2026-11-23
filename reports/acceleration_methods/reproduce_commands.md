# Reproduction

All output tags must be new. Frozen baseline evaluation on gnode1:

```bash
cd ~/storage2/projects/FastRoboPolicyBench_20261123
export PYTHONPATH=$PWD/third_party/rti-locked
export CUDA_VISIBLE_DEVICES=1
~/storage2/frpb_py312_env_20261123/bin/python -m reproductions.evaluation.pusht --method rti --task pusht --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --episodes 10 --rollout-batch 10 --seed-start 13600000 --device cuda --output runs/acceleration_methods/NEW_TAG/rti
```

Use method dp/new12 or ddim with --ddim-steps20 --action-chunk2/8 as in evaluator help. STEP uses frozen evaluate_student entry and3000-step reference; never train it here.

Report regeneration:
```powershell
.venv/cps-sdp/Scripts/python.exe -m reproductions.acceleration_methods.unified_report
```

For source-locked CP/Flow CPU probes and OneDP source probe, see each audit report. Their successful probes are not equivalent to task policy training.

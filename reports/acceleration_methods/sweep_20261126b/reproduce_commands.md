# Reproduction and retained assets

Status: VERIFIED execution records; the commands below reproduce the protocol into **new** directories. Do not overwrite the completed runs. The independent test is finished and must not become a tuning set. Its preregistration JSON intentionally retains its original pre-execution status; completed results are in independent_metrics.csv and verification.json.

## Laboratory environment

Host gnode1; repository `/home/zyzhong/storage2/projects/FastRoboPolicyBench_20261123`; Python `/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python`; RTX3090 GPU0, Torch2.5.1+cu121, FP32 eager. The new environment reads original dependencies through a .pth file; the original environment was not modified. Additional dependencies include torchvision0.20.1+cu121, loguru0.7.3, imageio-ffmpeg0.6.0 and setuptools75.6.0. The last fixes the old diffusers/distutils import on Python3.12. Initial failed baseline logs were retained, then only those jobs were retried.

```bash
cd /home/zyzhong/storage2/projects/FastRoboPolicyBench_20261123
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=third_party/rti-locked
PY=/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python
```

Author framework must be checked out at `9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4` in `third_party/mip_20261126`. Original dataset is `datasets/cps_repro/pusht-official.zip`; original EMA checkpoint/normalizer is `checkpoints/cps_repro/pusht-train0-ema.ckpt`. Their hashes, split and source hashes are retained in each `training_metadata/<method>/manifest.json`. The laboratory Git HEAD differs from the delivery branch; manifests record that HEAD and the actual source hashes, which are checked in verification.json. Do not infer source equality just from Git HEAD.

## Bounded fresh training

Run once per method (`mip`, `flow`, `psd`, `mf`), serially, with a unique output name. This is a short-budget reproduction, not a claim of full paper convergence. MF stopped at5454 updates due to the time cap. No extra long training is authorized or started by these delivery commands.

```bash
METHOD=flow
$PY -u -m reproductions.train.train_flow_family \
  --method "$METHOD" --upstream third_party/mip_20261126 \
  --archive datasets/cps_repro/pusht-official.zip \
  --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt \
  --output runs/acceleration_methods/reproduce_new/flow \
  --steps 10000 --max-seconds 1800
```

All four completed runs and full optimizer/scheduler/RNG checkpoints remain at `runs/acceleration_methods/sweep_20261126b/<method>/` on the laboratory host. Best-weight copies on the other storage volume are `/home/zyzhong/storage/frpb_model_backups_20261126/sweep_20261126b/<method>/best.pt`; queue.json contains verified SHA256 receipts. Large weights/data are intentionally excluded from Git. Raw trajectories and all original videos remain under each evaluation directory on the host and mirrored local runs directory.

## Frozen development inference

```bash
$PY -u -m reproductions.acceleration_methods.evaluate_roster \
  --model family --upstream third_party/mip_20261126 \
  --checkpoint runs/acceleration_methods/sweep_20261126b/flow/best.pt \
  --output runs/acceleration_methods/reproduce_new/flow10_dev \
  --nfe 10 --chunk 8 --seed-start 13600000 --media
```

For MIP use NFE2; for PSD/MF use NFE1 or2. Original Fast DP baseline uses `--model fast --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --nfe 20 --chunk 8`; DP uses `--model dp --nfe 100`; New12 uses `--model new12 --chunk 2` (other required path arguments unchanged). Recorded batch is always10. Default family initialization is zero. The single Gaussian Flow ablation used `--initialization gaussian` on the old development scenes only and failed to improve success count; it was not used to change the frozen independent candidate.

Independent evaluation used seeds27112600–27112649 as five batch10 groups and four frozen methods. See independent_preregistration.json and benchmark_queue.json for the exact registration and command records. **Do not rerun this test to select parameters.** All200 episode records, initial-observation parity receipts, raw per-decision calls and paired statistics are published here.

## CPU result recomputation and tests

With the retained raw run tree:

```bash
python -m reproductions.acceleration_methods.roster_report --root runs/acceleration_methods/sweep_20261126b --output reports/acceleration_methods/recomputed_new
python -m reproductions.acceleration_methods.independent_report --root runs/acceleration_methods/sweep_20261126b --output reports/acceleration_methods/recomputed_new
python -m reproductions.acceleration_methods.plot_roster --root runs/acceleration_methods/sweep_20261126b --report reports/acceleration_methods/sweep_20261126b
python -m unittest reproductions.tests.test_roster_delivery reproductions.tests.test_mip_diagnostics reproductions.tests.test_mip_media
```

Git-only users can recompute success/score from episodes.csv (episode_json retains the original fields), pooled timing percentiles/NFE from calls.csv and training curves from training_metadata JSONL. No weights are required for that arithmetic. Report generation excludes archived failed jobs and media timings. Seven delivery/diagnostic/media tests passed; official real-data forward/backward/reload gates for all four methods are retained in core_smoke_results.json.

Deployment-only Flow checkpoint `flow/deployment.pt` on the server contains EMA model/encoder/normalizer and metadata, without optimizer or raw weights. Its exact output equality check and SHA256 are in flow_deployment_receipt.json. This smaller export is a convenience artifact, **not a recommendation to replace Fast DP**, given the14/50 independent success result.

## Video meaning

The public eleven-policy montage and individual clips show simulation control, 10fps in control time, seed13600000 inside batch10. They do not show wall-clock inference speed. Public index.csv records source hashes and frozen checkpoint hashes. Original success/failure clips, states/actions/rewards, media parity receipts and long training logs are retained, rather than selecting only successful videos. Historical BC/ACT/Streaming DP video uses a different seed/protocol and is separately labelled.

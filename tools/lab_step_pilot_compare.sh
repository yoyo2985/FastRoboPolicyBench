#!/usr/bin/env bash
set -euo pipefail
base="$HOME/storage2"
cd "$base/projects/FastRoboPolicyBench_20261123"
exec >"$base/step_pilot_compare_20261123.log" 2>&1
export PYTHONPATH="$PWD/third_party/rti-locked"
export CUDA_VISIBLE_DEVICES=1
py="$base/frpb_py312_env_20261123/bin/python"
teacher=checkpoints/cps_repro/pusht-train0-ema.ckpt
student=runs/next_optimization/step_pilot_A_20261123a/best.pt
root=runs/next_optimization/pilot_compare_20261123a
"$py" -m reproductions.optimization.step_combined_smoke --teacher "$teacher" --student "$student" --upstream "$base/projects/step_official_20261123" --archive datasets/cps_repro/pusht-official.zip --device cuda --output "$root/checkpoint_restore"
"$py" -m reproductions.optimization.evaluate_student --teacher "$teacher" --student "$student" --upstream "$base/projects/step_official_20261123" --device cuda --episodes 10 --rollout-batch 10 --seed-start 13000000 --steps 2 --chunk 2 --output "$root/step2"
for setting in '2 2 ddim2' '4 2 ddim4' '20 8 fast20'; do
 read -r steps chunk label <<< "$setting"
 "$py" -m reproductions.evaluation.pusht --method ddim --task pusht --checkpoint "$teacher" --dataset datasets/cps_repro/pusht-official.zip --output "$root/$label" --episodes 10 --rollout-batch 10 --seed-start 13000000 --device cuda --ddim-steps "$steps" --action-chunk "$chunk"
done

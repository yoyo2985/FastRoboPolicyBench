"""Exercise the pinned official STEP predictor; synthetic data, no quality claim."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


STEP_COMMIT = "0a95f2c34a5e37013f9aa047e4be258de16b616b"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    upstream = args.upstream.resolve()
    commit = subprocess.check_output(['git', '-c', f'safe.directory={upstream.as_posix()}',
                                      '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != STEP_COMMIT:
        raise ValueError(f'Unreviewed STEP version: {commit}')
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    from diffusion_policy.model.action_predictor.action_predictor_transformer import ActionPredictorTransformer
    torch.manual_seed(42)
    # Published lowdim defaults, Push-T keypoint dimensions; raw normalized tensors.
    model = ActionPredictorTransformer(2, 20, 16, 2, 8).to(args.device)
    obs = torch.randn(2, 2, 20, device=args.device)
    history = torch.zeros(2, 8, 2, device=args.device)
    target = torch.randn(2, 16, 2, device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    prediction = model(history, obs)
    assert prediction.shape == target.shape
    loss = (prediction - target).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(history, obs)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / 'synthetic_smoke.pt'
    torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model(history, obs), expected, rtol=0, atol=0)
    result = dict(status='VERIFIED', scope='synthetic predictor forward/backward/checkpoint only',
                  trained_policy=False, closed_loop_tested=False, step_commit=commit,
                  torch=torch.__version__, device=str(args.device),
                  gpu=torch.cuda.get_device_name() if str(args.device).startswith('cuda') else None,
                  prediction_shape=list(prediction.shape), loss=float(loss.detach()),
                  parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (args.output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

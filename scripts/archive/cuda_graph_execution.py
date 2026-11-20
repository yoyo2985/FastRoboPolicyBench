"""Replay the unmodified FP32 U-Net with fixed buffers; verify whole-policy parity."""
import torch


def reset_policy(policy, rti):
    policy.reset()
    if rti:
        policy.initial_guess = True
        policy.guess = None


class GraphedUNet:
    def __init__(self, original):
        self.original = original
        self.cache = {}

    def __call__(self, sample, timestep, local_cond=None, global_cond=None, **kwargs):
        assert not kwargs
        def signature(value):
            return None if value is None else (tuple(value.shape), value.dtype, value.device)
        key = (signature(sample), signature(local_cond), signature(global_cond))
        if key not in self.cache:
            inputs = [value.clone() if value is not None else None
                      for value in [sample, local_cond, global_cond]]
            tick = torch.empty((1,), dtype=torch.long, device=sample.device)
            tick.copy_(torch.as_tensor(timestep).reshape(1))
            stream = torch.cuda.Stream(device=sample.device)
            stream.wait_stream(torch.cuda.current_stream(sample.device))
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    self.original(inputs[0], tick, local_cond=inputs[1], global_cond=inputs[2])
            torch.cuda.current_stream(sample.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.no_grad():
                output = self.original(inputs[0], tick, local_cond=inputs[1], global_cond=inputs[2])
            self.cache[key] = (inputs, tick, graph, output)
        inputs, tick, graph, output = self.cache[key]
        for destination, value in zip(inputs, [sample, local_cond, global_cond]):
            if destination is not None: destination.copy_(value)
        tick.copy_(torch.as_tensor(timestep).reshape(1))
        graph.replay()
        # Keep normal tensor ownership semantics even if a caller retains outputs.
        return output.clone()


def verify_and_install_graph(policy, observation, rti):
    """Compare full initial and subsequent actions, restoring the incoming RNG."""
    original = policy.model.forward
    graph = GraphedUNet(original)
    predictions = 3 if rti else 1
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[policy.device]):
            cpu_before = torch.get_rng_state()
            gpu_before = torch.cuda.get_rng_state(policy.device)
            reset_policy(policy, rti)
            expected = []
            for _ in range(predictions):
                expected.append({k: v.clone() for k, v in policy.predict_action(observation).items()})
            cpu_after, gpu_after = torch.get_rng_state(), torch.cuda.get_rng_state(policy.device)
            policy.model.forward = graph
            torch.set_rng_state(cpu_before)
            torch.cuda.set_rng_state(gpu_before, policy.device)
            reset_policy(policy, rti)
            max_error = 0.0
            for reference in expected:
                actual = policy.predict_action(observation)
                assert actual.keys() == reference.keys()
                for key in reference:
                    max_error = max(max_error, float((reference[key] - actual[key]).abs().max()))
                    assert torch.equal(reference[key], actual[key]), (key, max_error)
            assert torch.equal(torch.get_rng_state(), cpu_after)
            assert torch.equal(torch.cuda.get_rng_state(policy.device), gpu_after)
        reset_policy(policy, rti)
        return {'enabled': True, 'exact_output_equal': True, 'exact_rng_consumption_equal': True,
                'predictions_checked': predictions, 'max_action_error': max_error,
                'batch_size': len(next(iter(observation.values()))),
                'dtype': str(next(policy.model.parameters()).dtype),
                'scope': 'Same model operators and FP32 weights; graph replay only. Diffusion scheduler, steps, observations, actions and physics unchanged.'}
    except Exception as error:
        policy.model.forward = original
        reset_policy(policy, rti)
        return {'enabled': False, 'fallback': 'original_eager_forward', 'error': repr(error)}

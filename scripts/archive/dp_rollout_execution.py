"""Remove debug profiling without changing DP's denoising statements."""
import ast
import inspect
import textwrap
import types
import torch


def profiler_free_sampler(policy):
    original = policy.conditional_sample
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    kept, removed = [], []
    for statement in function.body:
        text = ast.unparse(statement)
        if (text == 'profiler = cProfile.Profile()' or text in ['profiler.enable()', 'profiler.disable()']
                or (isinstance(statement, ast.With) and "open('profile.prof', 'w')" in text)):
            removed.append(text)
        else:
            kept.append(statement)
    assert len(removed) == 4, 'Upstream profiling structure changed; inspect before applying'
    function.body = kept
    ast.fix_missing_locations(tree)
    namespace = dict(original.__func__.__globals__)
    exec(compile(tree, '<profiler-free-original-dp>', 'exec'), namespace)
    return types.MethodType(namespace[function.name], policy), ast.unparse(tree)


def verify_and_remove_profiler(policy, observation):
    """Preserve incoming RNG state and require exact full action equality."""
    original = policy.conditional_sample
    clean, source = profiler_free_sampler(policy)
    with torch.no_grad(), torch.random.fork_rng(devices=[policy.device]):
        cpu_state = torch.get_rng_state()
        gpu_state = torch.cuda.get_rng_state(policy.device)
        reference = policy.predict_action(observation)
        cpu_after = torch.get_rng_state()
        gpu_after = torch.cuda.get_rng_state(policy.device)
        policy.conditional_sample = clean
        try:
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(gpu_state, policy.device)
            candidate = policy.predict_action(observation)
            assert reference.keys() == candidate.keys()
            assert all(torch.equal(reference[k], candidate[k]) for k in reference)
            assert torch.equal(torch.get_rng_state(), cpu_after)
            assert torch.equal(torch.cuda.get_rng_state(policy.device), gpu_after)
        except BaseException:
            policy.conditional_sample = original
            raise
    return {'exact_output_equal': True, 'exact_rng_consumption_equal': True,
            'action_max_error': 0.0, 'removed': 'cProfile enable/disable and profile.prof write only',
            'batch_size': len(next(iter(observation.values()))), 'transformed_sampler_source': source}

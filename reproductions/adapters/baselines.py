"""Execute frozen archived CPS policies with the current evaluator."""
import ast
from collections import deque
from contextlib import chdir, redirect_stdout
import hashlib
import importlib
import inspect
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from reproductions.datasets.cps_tasks import TASKS

ARCHIVE = Path(__file__).resolve().parents[2] / "scripts" / "archive"


def archived_definitions(filename, selected, namespace):
    """Execute archived inference definitions without their WSL entry points."""
    path = ARCHIVE / filename
    original = ast.parse(path.read_text(encoding="utf-8"))
    definitions = [node for node in original.body if getattr(node, "name", "") in selected]
    if {node.name for node in definitions} != set(selected):
        raise ValueError(f"Missing archived inference symbols in {filename}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def load_student(dp, task_name, method):
    task = TASKS[task_name]
    grip = list(range(9, task.action_dim, 10)) if task.arms else []
    ns = {"torch": torch, "nn": nn, "H": task.future, "DA": task.action_dim, "DO": task.obs_dim,
          "TASK": task_name, "GRIP": grip, "CONT": [i for i in range(task.action_dim) if i not in grip]}
    original = archived_definitions(
        "plan_transfer_state_20261110.py", ["model_new", "shift", "features", "plan_from", "Student"], ns
    )
    archive = next(Path("local/archives/experiments").glob("03_*"))
    path = archive / "models" / task_name / "student.pt"
    expected = json.loads(Path("records/selected-protocol.json").read_bytes())["model_sha256"][task_name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Archived controller checkpoint hash mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if method == "old10":
        return original["Student"](dp, payload["legacy_payload"], 10, 2, 0.25, 0.05)
    old = SimpleNamespace(**original)
    long = archived_definitions(
        "score_residual_adapter12_20261111.py", ["TemporalAdapter", "side_features", "Student"],
        {"torch": torch, "nn": nn, "math": math, "m": old, "H": task.future,
         "DA": task.action_dim, "DO": task.obs_dim},
    )
    if task.future >= 12:
        return long["Student"](dp, payload, 1)

    # The archived short branch uses the same sequence alignment and replaces
    # only the delta assignment, as in horizon_gated_adapter12_20261111.py.
    import textwrap

    short = archived_definitions(
        "horizon_gated_adapter12_20261111.py", ["GatedTemporal", "ShortStudent"],
        {"torch": torch, "nn": nn, "math": math, "m": old, "s": SimpleNamespace(**long),
         "DA": task.action_dim},
    )
    source = textwrap.dedent(inspect.getsource(long["Student"].predict_action))
    before = ("update=self.adapter((local-self.lm)/self.ls,(context-self.cm)/self.cs)\n"
              "        delta=(raw+update).clamp(-.05,.05)*.25")
    after = ("residual,gate=self.adapter((local-self.lm)/self.ls,(context-self.cm)/self.cs)\n"
             "        anchor=raw.clamp(-.05,.05)*.25\n"
             "        delta=anchor+gate*((field-guess)[:,1:,:DA]-anchor)+residual")
    if source.count(before) != 1:
        raise ValueError("Archived short branch substitution no longer matches")
    exec(compile(source.replace(before, after), "<archived-short-branch>", "exec"), long)
    short["ShortStudent"].predict_action = long["predict_action"]
    return short["ShortStudent"](dp, payload, 1)


class FrozenPolicy:
    def __init__(self, policy, dp, method, task, device, chunk, execution):
        self.policy = policy
        self.dp = dp
        self.method = method
        self.task = task
        self.device = device
        self.chunk = chunk
        self.execution = execution
        self.history = deque(maxlen=2)
        self.forward_calls = self.nfe = 0
        self.dp.model.register_forward_hook(self.count_nfe)
        for name in ("net", "adapter"):
            module = getattr(policy, name, None)
            if module is not None:
                module.register_forward_hook(self.count_model)

    def count_model(self, *args):
        self.forward_calls += 1

    def count_nfe(self, *args):
        self.forward_calls += 1
        self.nfe += 1

    def reset(self, batch_size, seed):
        self.batch_size = batch_size
        self.policy.reset()
        if self.method == "rti":
            self.dp.initial_guess, self.dp.guess = True, None
        self.history.clear()
        self.forward_calls = self.nfe = 0

    def observe(self, obs):
        self.history.append(np.atleast_2d(obs))

    @torch.no_grad()
    def predict(self, obs):
        single = obs.ndim == 1
        state = np.atleast_2d(obs)
        if not self.history:
            self.history.extend([state, state])
        x = torch.from_numpy(np.stack(self.history, axis=1)).to(self.device)
        inputs = {"obs": x}
        if self.task == "pusht":
            inputs["obs_mask"] = torch.ones_like(x, dtype=torch.bool)
        with redirect_stdout(io.StringIO()):
            result = self.policy.predict_action(inputs)["action"]
        if result.shape != (self.batch_size, self.chunk, TASKS[self.task].action_dim):
            raise ValueError(f"Unexpected archive action chunk: {result.shape}")
        # Original baseline evaluator forwards absolute actions without a
        # separate policy-space clip, relying on the task actuator.
        return (result[0] if single else result).cpu().numpy()

    def get_stats(self):
        return {"model_forward_calls": self.forward_calls, "nfe": self.nfe, "action_chunk": self.chunk}


def load_baseline(checkpoint, device, task, method, rollout_batch=1, use_graph=False):
    import diffusion_policy
    from omegaconf import OmegaConf

    sys.path.insert(0, str(ARCHIVE))
    try:
        base = importlib.import_module("evaluate_paper_alignment")
        base.OFFICIAL = Path(next(iter(diffusion_policy.__path__))).parent
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        job = {"task": task, "observation": "state", "method": "rti_clip" if method == "rti" else "dp"}
        dp, _, _, _ = base.build_policy(job, {"checkpoint_target": str(checkpoint.resolve())})
        dp.eval().to(device)
        def observations(size):
            inputs = {"obs": torch.zeros((size, 2, TASKS[task].obs_dim), device=device)}
            if task == "pusht":
                inputs["obs_mask"] = torch.ones_like(inputs["obs"], dtype=torch.bool)
            return inputs

        execution = {"graph": {"enabled": False}}
        if method != "rti" and device.type == "cuda":
            from dp_rollout_execution import verify_and_remove_profiler

            with TemporaryDirectory() as scratch, chdir(scratch), redirect_stdout(io.StringIO()):
                execution["profiler"] = verify_and_remove_profiler(dp, observations(1))
        if use_graph and device.type == "cuda":
            from cuda_graph_execution import verify_and_install_graph

            with redirect_stdout(io.StringIO()):
                execution["graph"] = verify_and_install_graph(dp, observations(rollout_batch), method == "rti")
    finally:
        sys.path.remove(str(ARCHIVE))
    policy = load_student(dp, task, method) if method in {"old10", "new12"} else dp
    return FrozenPolicy(policy, dp, method, task, device, {"dp": 8, "rti": 1}.get(method, 2), execution)

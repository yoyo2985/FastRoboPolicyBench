# Sampler environment isolation

The historical environment may lack UniPC or DEIS. The CPU smoke reports each
missing scheduler as `NOT_AVAILABLE`; available schedulers continue independently.
Do not upgrade diffusers in the historical baseline environment.

If newer schedulers are required, create a separate phase2 virtual environment
using the existing Python interpreter and install a compatible modern diffusers
release there. Record exact Python, torch, diffusers, huggingface-hub and NumPy
versions with `pip freeze`; retain the resolver log. Reuse read-only checkpoints.
First run `python -m reproductions.phase2_optimization.sampler_smoke` in that
environment. Then verify strict checkpoint loading and same-seed DDIM action
equivalence against the historical environment before closed-loop screening.
Dependency changes may alter scheduler defaults and numerical behavior; modern
environment timings and quality must be labelled separately and have matched
baselines. A successful CPU smoke is only an interface test, not policy evidence.

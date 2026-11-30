"""CPU fixture: early environment completion and final partial chunk."""
import importlib.util
from pathlib import Path
p=Path(__file__).with_name('plot_final_afdp_budgets.py');spec=importlib.util.spec_from_file_location('afdp_plot',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
s=dict(rollout_batch=2);episodes=[dict(seed=100,steps=3),dict(seed=101,steps=10)];calls=[dict(seed=100,actions_offered=8,actions_executed=11,nfe=20),dict(seed=100,actions_offered=8,actions_executed=2,nfe=0)]
rows,env=module.derive(s,episodes,calls)
assert [r['provided_C'] for r in rows]==[8,8] and [r['actual_group_C'] for r in rows]==[8,2]
assert [r['active_environment_delivery_C'] for r in env]==[3,8,2]
assert sum(r['actions_executed'] for r in rows)==13 and [r['actual_nfe_per_batch_decision'] for r in rows]==[20,0]
bad=[dict(calls[0],actions_executed=16),calls[1]]
try:module.derive(s,episodes,bad)
except ValueError:pass
else:raise AssertionError('Offered8 incorrectly accepted as all environments execute8')
print('CPU_AFDP_ACTUAL_BUDGET_FIXTURE_PASS; no scientific test episodes')

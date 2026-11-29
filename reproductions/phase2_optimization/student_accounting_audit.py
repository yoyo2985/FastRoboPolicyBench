"""Append student-call semantics without rewriting historical outcome summaries."""
import hashlib,json
from pathlib import Path

def main():
 root=Path('runs/phase2_optimization/c_training_20261128b')
 for path in root.glob('distill*_eval_*/statistics/summary.json'):
  raw=json.loads(path.read_text());source=path.parent.parent/'student_source.json'
  if not source.exists():continue
  payload=dict(status='PROVENANCE_ACCOUNTING_CORRECTION',summary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               student_source=json.loads(source.read_text()),student_network_calls=raw['nfe'],
               original_teacher_weight_forward_calls=0,online_teacher_calls=0,
               original_recorded_dp_unet_calls=raw.get('original_dp_unet_calls'),
               explanation='The roster fast-policy label inherited teacher accounting, but load_distilled replaces weights on CPU before any GPU forward. Architecture sharing is not teacher-weight inference.',
               outcome_fields_unchanged=True)
  target=path.parent/'student_accounting_audit.json'
  with target.open('x') as stream:json.dump(payload,stream,indent=2)

if __name__=='__main__':main()

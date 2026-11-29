import json
from pathlib import Path
for path in Path('runs/phase2_optimization').rglob('failure.json'):
 print('FAIL',str(path),json.loads(path.read_text()).get('traceback'))
for pattern in ('b3_full*','b4_full*','d1_full*','d2_full*','d3_full*'):
 for root in Path('runs/phase2_optimization').glob(pattern):
  rows=[]
  for path in root.rglob('summary.json'):
   d=json.loads(path.read_text())
   if d.get('status')=='DONE':rows.append((d['success_count'],d['episodes'],str(path),d.get('mean_score'),d.get('prediction_ms_all_calls')))
  print('GROUP',root,'episodes',sum(r[1] for r in rows))
  for row in sorted(rows,reverse=True)[:16]:print('ROW',row)
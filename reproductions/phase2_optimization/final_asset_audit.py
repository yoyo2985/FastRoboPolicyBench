"""Print all seven task asset requirements and actual local availability; no GPU."""
import json
from pathlib import Path
from reproductions.optimization.evaluate import spec_for

def main():
 rows=[]
 for task in ('pusht','blockpush','lift','can','square','tool_hang','transport'):
  try:
   method,ddim,weight,dataset=spec_for(task,'fast_dp')
   rows.append(dict(task=task,weight=weight,weight_exists=Path(weight).is_file(),dataset=dataset,dataset_exists=Path(dataset).is_file(),fast_nfe=ddim[0],chunk=ddim[1]))
  except Exception as e:rows.append(dict(task=task,status='NOT_AVAILABLE',reason=repr(e)))
 print(json.dumps(rows,indent=2))
if __name__=='__main__':main()

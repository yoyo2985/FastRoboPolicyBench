"""B2 actual closed-loop arbitrary-grid DDIM evaluation."""
import argparse,json,sys
from pathlib import Path
from reproductions.phase2_optimization import evaluate as base
from reproductions.phase2_optimization.spacing import install

def main():
 p=argparse.ArgumentParser();p.add_argument('--spacing',required=True);p.add_argument('--endpoint',default='legacy');a,rest=p.parse_known_args()
 original=base.load
 def load(checkpoint,device,scheduler,nfe,chunk):
  policy=original(checkpoint,device,scheduler,nfe,chunk)
  policy.execution.update(install(policy.dp.noise_scheduler,nfe,a.spacing,a.endpoint))
  return policy
 base.load=load
 sys.argv=[sys.argv[0],'--scheduler','ddim']+rest
 base.main()
 output=Path(rest[rest.index('--output')+1])
 path=output/'statistics'/'summary.json'
 data=json.loads(path.read_text());data['method']='phase2-spacing-'+a.endpoint+'-'+a.spacing+'-'+str(data['nfe_per_decision']);data['spacing']=a.spacing;data['endpoint']=a.endpoint
 path.write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()

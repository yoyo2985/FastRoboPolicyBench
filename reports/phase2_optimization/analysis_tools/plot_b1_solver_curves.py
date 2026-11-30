"""Same first ten development environments, actual solver/NFE curves."""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);groups={};sources={};records=[]
for dirname in ['ddim_20261128a','b1_20261128b','extension_20261128a','modern_full_20261128a']:
 for path in (a.root/dirname).rglob('summary.json'):
  d=json.loads(path.read_text());method=d.get('method','');config=path.parent.parent.name
  if d.get('status')!='DONE' or d.get('seed_start')!=28112800 or d.get('inference_seed')!=42 or d.get('rollout_batch')!=10 or d.get('action_chunk')!=8 or d.get('episodes')!=10:continue
  if dirname=='ddim_20261128a' and method.startswith('phase2-ddim-'):label='DDIM (historical dependency)'
  elif dirname=='b1_20261128b' and method.startswith('phase2-dpmpp-'):label='DPM++ raw (historical dependency)'
  elif dirname=='extension_20261128a' and config.startswith('dpmpp_clip_'):label='DPM++ + project clipping'
  elif dirname=='modern_full_20261128a' and method.startswith('phase2-unipc-'):label='UniPC (modern dependency)'
  elif dirname=='modern_full_20261128a' and method.startswith('phase2-deis-'):label='DEIS (modern dependency)'
  else:continue
  calls=path.parent/'calls.csv';rows=list(csv.DictReader(calls.open()));delays=[float(r['prediction_ms']) for r in rows];nfe=d['nfe_per_decision'];entry=dict(label=label,nfe=nfe,successes=d['success_count'],episodes=10,p95_ms=float(np.percentile(delays,95)),method=method,summary=str(path),calls=str(calls));groups.setdefault(label,[]).append(entry);records.append(entry)
  for source in [path,calls]:sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
styles=[('o','-'),('s','--'),('^',':'),('D','-.'),('x',(0,(1,2)))];colors=['#0072B2','#D55E00','#009E73','#CC79A7','#444444']
for field,ylabel,name in [('successes','Successes / 10 development environments','solver_nfe_success'),('p95_ms','Pooled actual adapter-call P95 (ms)','solver_nfe_latency')]:
 fig,ax=plt.subplots(figsize=(10,6))
 for (label,rows),(marker,ls),color in zip(groups.items(),styles,colors):
  rows=sorted(rows,key=lambda r:r['nfe']);ax.plot([r['nfe'] for r in rows],[r[field] for r in rows],marker=marker,linestyle=ls,color=color,label=label,linewidth=1.6,markersize=7,alpha=.9)
 ax.set(xlabel='Actual network evaluations per decision',ylabel=ylabel,title='DEVELOPMENT_ONLY | same 10 environments 28112800–28112809\ninference42, batch10, C8; overlapping zero curves are not jittered');ax.set_xticks([4,6,8,10,15,20]);ax.grid(alpha=.2);ax.legend(fontsize=9,loc='best')
 if field=='successes':ax.set_ylim(-.35,10.4);ax.set_yticks(range(0,11,2))
 fig.text(.5,.015,'Solver endpoints/clipping and dependency versions differ; timing is not a pure cross-version algorithm speedup.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.04,1,1))
 for ext in ['png','svg','pdf']:fig.savefig(a.output/(name+'.'+ext),dpi=180)
 plt.close(fig)
(a.output/'source.json').write_text(json.dumps(dict(records=records,source_sha256=sources,scope='same first ten development environments; no frozen-test data; P95 pooled actual calls'),indent=2))

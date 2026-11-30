"""Append pure-inference evidence without counting scientific rollout episodes."""
import argparse,csv,json,hashlib,re
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flat(d,prefix=''):
 result={}
 for k,v in d.items():
  key=prefix+k
  if isinstance(v,dict):result.update(flat(v,key+'.'))
  else:result[key]=json.dumps(v) if isinstance(v,list) else v
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--full-metrics',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.full_metrics.resolve()==a.output.resolve() or a.output.exists():raise FileExistsError('Distinct new output required')
 with a.full_metrics.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 sources=[dict(path=str(a.full_metrics),sha256=sha(a.full_metrics))];formal=len(rows)
 for r in rows:
  for col in list(r):
   if 'prediction_ms_all_calls' in col:
    try:v=json.loads(r[col])
    except (ValueError,TypeError):continue
    if isinstance(v,dict):
     for key,value in v.items():r['formal_prediction_ms_all_calls.'+key]=value
  formal_source=r.get('source',r.get('source_summary',''))
  actual_path=Path(formal_source)
  if not actual_path.is_file():actual_path=a.runs/formal_source
  if formal_source and actual_path.is_file():
   try:actual=json.loads(actual_path.read_text(encoding='utf-8-sig'))
   except (ValueError,OSError):actual={}
   if actual:
    for key in ('prediction_ms_all_calls','prediction_ms_first_call','prediction_ms_excluding_first_6_calls_per_episode'):
     for k,v in actual.get(key,{}).items():r['formal_'+key+'.'+k]=v
    times=actual.get('prediction_ms_all_calls',{});r['formal_prediction_p50_ms']=times.get('median',times.get('p50',''));r['formal_prediction_p95_ms']=times.get('p95','');r['formal_prediction_p99_ms']=actual.get('p99_ms',times.get('p99',''));r['formal_first_process_ms']=actual.get('first_ms',actual.get('prediction_ms_first_call',{}).get('mean',''))
    r['formal_source_summary_sha256']=sha(actual_path);sources.append(dict(path=str(actual_path),sha256=sha(actual_path)))
  if r.get('summary'):
   try:d=json.loads(r['summary'])
   except ValueError:continue
   for key in ('prediction_ms_all_calls','prediction_ms_first_call','prediction_ms_excluding_first_6_calls_per_episode'):
    for k,v in d.get(key,{}).items():r['formal_'+key+'.'+k]=v
   for key in ('p99_ms','first_ms','max_ms'):r['formal_'+key]=d.get(key,'')
 roots=[x for x in a.runs.rglob('D1_microbench*') if x.is_dir()];seen=set()
 for root in roots:
  for path in root.rglob('microbenchmark.json'):
   d=json.loads(path.read_text(encoding='utf-8-sig'));case=path.parent.name;seen.add((str(root),case));r=dict(row_type='PURE_INFERENCE_MICROBENCH',formal_episodes=0,episodes=0,source=str(path),source_sha256=sha(path),case=case,status=d.get('status'),scope=d.get('scope'),raw_microbenchmark_json=json.dumps(d,ensure_ascii=False));r.update(flat(d,'micro.'));rows.append(r);sources.append(dict(path=str(path),sha256=sha(path)))
  failedcases={}
  for path in root.glob('*.log'):
   text=path.read_text(encoding='utf-8',errors='replace');case=path.stem
   if case=='driver_failures':
    for line in text.splitlines():
     match=re.search(r'(fast|flow)[ _]+(fp32|tf32|fp16|bf16|inference|graph_tf32|graph|compile)',line)
     if match:failedcases[match[1]+'_'+match[2]]=(path,line)
   elif any(word in text.lower() for word in ('traceback','timed out','timeout','failed','error:','killed')):failedcases[case]=(path,text)
  for case,(path,error) in failedcases.items():
   if (str(root),case) in seen:continue
   rows.append(dict(row_type='PURE_INFERENCE_MICROBENCH',formal_episodes=0,episodes=0,case=case,status='FAILED_WITHOUT_RESULT',scope='inference driver failure only; no closed-loop episodes',source=str(path),source_sha256=sha(path),error=error));sources.append(dict(path=str(path),sha256=sha(path)));seen.add((str(root),case))
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with a.output.open('x',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 receipt=a.output.with_suffix(a.output.suffix+'.sources.json')
 with receipt.open('x',encoding='utf-8') as f:json.dump(dict(formal_input_rows=formal,micro_rows=len(rows)-formal,micro_formal_episodes=0,sources=sources,output_sha256=sha(a.output),scope='Exact available fields retained; missing metrics blank, not imputed; process-first/steady/compile setup remain distinct'),f,indent=2)
 print(json.dumps(dict(formal_rows=formal,micro_rows=len(rows)-formal)))
if __name__=='__main__':main()

"""Derived graph NFE accounting; never rewrites historical hook counters."""
import argparse,csv,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for f in a.root.rglob('summary.json'):
        request=f.parent/'request.json'
        if not request.exists():continue
        q=json.loads(request.read_text());s=json.loads(f.read_text())
        if not q.get('graph') or s.get('status')!='DONE':continue
        calls=list(csv.DictReader((f.parent/'calls.csv').open()));n=int(q['nfe'])
        recorded=sum(int(float(r['nfe'])) for r in calls)
        rows.append(dict(source=str(f),recorded_adapter_nfe=recorded,derived_schedule_nfe=n*len(calls),agreement=recorded==n*len(calls),calls=len(calls),nfe_per_schedule=n,derivation='Static schedule agreement check against adapter accounting; not a device-profiler measurement; excludes capture/startup',raw_modified=False))
    (a.output/'graph_nfe_derived.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()

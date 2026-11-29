"""Export only deployment tensors and grid, retaining the original training file."""
import argparse,hashlib,json,time
from pathlib import Path
import torch

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(4);started=time.perf_counter();source=torch.load(a.source,map_location='cpu',weights_only=False)
    payload=dict(student=source['student'],manifest=source['manifest'],export_provenance=dict(source=str(a.source),source_sha256=sha(a.source),optimizer_omitted=True))
    a.output.parent.mkdir(parents=True,exist_ok=True);temporary=a.output.with_suffix('.partial')
    torch.save(payload,temporary)
    check=torch.load(temporary,map_location='cpu',weights_only=False)
    if check['manifest']['student_grid']!=source['manifest']['student_grid'] or set(check['student'])!=set(source['student']):raise ValueError('Export metadata or keys changed')
    if not all(torch.equal(check['student'][key],tensor) for key,tensor in source['student'].items()):raise ValueError('Export tensor changed')
    temporary.replace(a.output)
    receipt=dict(status='EXACT_TENSORS_AND_GRID_VERIFIED',source=str(a.source),source_sha256=payload['export_provenance']['source_sha256'],deployment=str(a.output),deployment_sha256=sha(a.output),source_bytes=a.source.stat().st_size,deployment_bytes=a.output.stat().st_size,seconds=time.perf_counter()-started,training_file_preserved=True,closed_loop_claim=False)
    with a.output.with_suffix('.receipt.json').open('x') as stream:json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()

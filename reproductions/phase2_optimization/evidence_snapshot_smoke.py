"""CPU snapshot inclusion/hash/exclusivity fixture; no scientific evidence."""
import tempfile,tarfile,hashlib,csv
from pathlib import Path
from reproductions.phase2_optimization.evidence_snapshot import snapshot

def main():
 with tempfile.TemporaryDirectory(dir='runs') as temp:
  r=Path(temp);source=r/'runs/phase2_optimization';source.mkdir(parents=True);(source/'stage').mkdir()
  contents={'stage/summary.json':b'{"status":"DONE"}','stage/calls.csv':b'nfe\n10\n','stage/train.jsonl':b'{"loss":1}\n','stage/chart.png':b'PNG_FIXTURE','stage/raw.npz':b'NPZ_FIXTURE','stage/model.pt':b'WEIGHT_FIXTURE','stage/video.mp4':b'VIDEO_FIXTURE'}
  for path,data in contents.items():(source/path).write_bytes(data)
  out=r/'full';receipt=snapshot(source,out)
  with tarfile.open(out/'evidence.tar.gz') as tar:
   members=tar.getnames();assert set(members)=={'runs/phase2_optimization/'+p for p in contents if Path(p).suffix in ('.json','.csv','.jsonl','.png')}
   for member in members:assert tar.extractfile(member).read()==contents[member.removeprefix('runs/phase2_optimization/')]
  rows=list(csv.DictReader((out/'inventory.csv').open()))
  for row in rows:assert row['sha256']==hashlib.sha256(contents[row['path'].removeprefix('runs/phase2_optimization/')]).hexdigest()
  assert receipt['final_usable'] and receipt['source_mutated']==False
  try:snapshot(source,out)
  except FileExistsError:pass
  else:raise AssertionError('Snapshot overwrote output')
  interim=snapshot(source,r/'intermediate',True);assert not interim['final_usable']
 print('CPU_EVIDENCE_SNAPSHOT_FIXTURE_PASS')
if __name__=='__main__':main()

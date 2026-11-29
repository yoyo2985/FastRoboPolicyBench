"""Audit proposed test integer tokens against accessible project text and archives."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

def main():
    root = Path.cwd()
    target = root/'runs/phase2_optimization/test_registry_20261128.json'
    if target.exists():
        raise FileExistsError(target)
    proposed = list(range(39112800,39112900)) + list(range(39113000,39113050))
    pattern = re.compile(rb'(?<![0-9])(?:391128[0-9]{2}|391130[0-4][0-9])(?![0-9])')
    scanned = 0
    failures = []
    collisions = []
    suffixes = {'.json','.jsonl','.csv','.yaml','.yml','.md','.txt','.py','.sh'}
    for base in ('runs','reports','records','docs','reproductions','local/archives'):
        for path in (root/base).rglob('*'):
            if not path.is_file() or path.resolve()==Path(__file__).resolve(): continue
            if path.suffix.lower() in suffixes:
                try:
                    content = path.read_bytes(); scanned += 1
                    if pattern.search(content): collisions.append(str(path))
                except OSError as exc: failures.append([str(path),str(exc)])
            elif path.suffix.lower()=='.zip':
                try:
                    with zipfile.ZipFile(path) as archive:
                        for name in archive.namelist():
                            if Path(name).suffix.lower() in suffixes:
                                scanned += 1
                                if pattern.search(archive.read(name)): collisions.append(str(path)+'::'+name)
                except (OSError,zipfile.BadZipFile) as exc: failures.append([str(path),str(exc)])
    data=dict(status='SEALED' if not collisions and not failures else 'AUDIT_FAILED',
              pusht_environment_seeds=proposed[:100],cross_task_environment_seeds=proposed[100:],
              inference_seeds=[42,123],training_seeds=[42,123,2027],
              scanned_text_files=scanned,collisions=collisions,unreadable=failures,
              scope='accessible project text and text ZIP members; binary assets are not interpreted',
              selection_rule='No final test episode may run until candidate manifest is frozen')
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(data,indent=2))
    print(json.dumps(dict(status=data['status'],scanned=scanned,collisions=len(collisions),unreadable=len(failures),sha256=hashlib.sha256(target.read_bytes()).hexdigest())))

if __name__=='__main__': main()

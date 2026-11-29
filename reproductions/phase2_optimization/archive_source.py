"""Append-only, content-addressed source receipts for experimental runs."""
import hashlib
import json
from pathlib import Path

def archive_sources(output, paths):
    destination=Path(output)/'source_snapshot'
    destination.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for item in paths:
        path=Path(item)
        if not path.is_file():
            receipts.append(dict(source=str(path),status='UNAVAILABLE'))
            continue
        content=path.read_bytes();digest=hashlib.sha256(content).hexdigest()
        target=destination/(digest+'_'+path.name)
        if target.exists():
            if target.read_bytes()!=content:raise ValueError('Source archive collision')
        else:
            with target.open('xb') as stream:stream.write(content)
        receipts.append(dict(source=str(path),sha256=digest,archive=str(target),status='VERIFIED_CURRENT_SOURCE_BYTES'))
    receipt=destination/'receipt.json'
    if not receipt.exists():
        with receipt.open('x',encoding='utf-8') as stream:json.dump(receipts,stream,indent=2)
    return receipts

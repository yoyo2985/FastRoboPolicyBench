"""Resume only environment-failed benchmark jobs after the first queue exits."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    target=a.root/'benchmark_environment_retries.json'
    if target.exists():raise FileExistsError(target)
    status=dict(status='WAITING_FOR_ORIGINAL_QUEUE',jobs=[])
    def persist():target.write_text(json.dumps(status,indent=2))
    persist()
    deadline=time.monotonic()+1800
    while True:
        original=json.loads((a.root/'benchmark_queue.json').read_text())
        if original['status']!='RUNNING':break
        if time.monotonic()>deadline:raise TimeoutError('Original benchmark still active')
        time.sleep(5)
    for job in original['jobs']:
        if job['status']!='FAILED':continue
        source_log=a.root/(job['label']+'.log')
        text=source_log.read_text()
        if "No module named 'distutils'" not in text:
            status['jobs'].append(dict(label=job['label'],status='NOT_RETRIED_UNKNOWN_FAILURE'));persist();continue
        output=Path(job['output'])
        if not output.resolve().is_relative_to(a.root.resolve()):raise ValueError('Unsafe output path')
        archived=a.root/'_failed_environment'/job['label'];archived.parent.mkdir(exist_ok=True)
        if archived.exists():raise FileExistsError(archived)
        if output.exists():output.rename(archived)
        row=dict(label=job['label'],status='RUNNING',original_failure=str(source_log),archived=str(archived))
        status.update(status='RETRYING');status['jobs'].append(row);persist()
        with (a.root/(job['label']+'_retry.log')).open('x') as stream:
            code=subprocess.run(job['command'],stdout=stream,stderr=subprocess.STDOUT).returncode
        row.update(status='COMPLETE' if code==0 else 'FAILED',exit_code=code);persist()
    status.update(status='COMPLETE',ended=time.time());persist()


if __name__=='__main__':main()

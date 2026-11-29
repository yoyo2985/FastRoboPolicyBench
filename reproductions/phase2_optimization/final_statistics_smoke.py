"""CPU fixtures for clustering and exact paired test."""
import numpy as np
import json,sys,tempfile
from pathlib import Path
from reproductions.phase2_optimization.final_statistics import cluster_interval,exact_mcnemar

def main():
    gain=np.ones((10,2))
    assert cluster_interval(gain)==[1.,1.]
    x=np.array([[-1.],[0.],[1.],[1.]])
    assert cluster_interval(x)==cluster_interval(np.repeat(x,2,axis=1))
    assert exact_mcnemar(0,0)==1. and exact_mcnemar(10,0)==2/1024
    from reproductions.phase2_optimization.final_statistics import main as analyze
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'inputs'
        for task in ('pusht','lift'):
            for candidate in ('reference','student'):
                directory=root/task/candidate;directory.mkdir(parents=True)
                (directory/'summary.json').write_text(json.dumps(dict(status='DONE',task=task,candidate_id=candidate,inference_seed=42)))
                (directory/'episodes.json').write_text(json.dumps([dict(seed=1,success=True,score=1.),dict(seed=2,success=False,score=.2)]))
        previous=sys.argv
        try:
            sys.argv=['fixture',str(root),'--reference','reference','--task','pusht','--output',str(Path(temp)/'out')];analyze()
        finally:sys.argv=previous
        import csv
        rows=list(csv.DictReader((Path(temp)/'out/statistical_analysis.csv').open()))
        assert len(rows)==2 and all(int(row['episodes'])==2 for row in rows)
    print('ENVIRONMENT_CLUSTER_AND_EXACT_PAIRED_FIXTURES_PASSED')

if __name__=='__main__':main()

"""Audit stored trajectories without inferring equality from scores or hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    rows={}
    with np.load(a.reference,allow_pickle=False) as left,np.load(a.candidate,allow_pickle=False) as right:
        same_keys=set(left.files)==set(right.files)
        for key in sorted(set(left.files)|set(right.files)):
            if key not in left or key not in right:
                rows[key]=dict(status='MISSING',in_reference=key in left,in_candidate=key in right);continue
            x,y=left[key],right[key]
            shape_equal=x.shape==y.shape
            exact=shape_equal and bool(np.array_equal(x,y))
            reward='reward' in key.lower()
            numerical=False;maximum=None;different=None;first=None
            if shape_equal:
                differing=np.not_equal(x,y)
                different=int(np.count_nonzero(differing))
                if different:first=np.argwhere(differing)[0].tolist()
                if np.issubdtype(x.dtype,np.number) and np.issubdtype(y.dtype,np.number):
                    difference=np.abs(x.astype(np.float64)-y.astype(np.float64))
                    maximum=float(difference.max()) if difference.size else 0.0
                    numerical=bool(np.allclose(x,y,atol=1e-12,rtol=0,equal_nan=False))
                else:numerical=exact
            accepted=numerical if reward else exact
            rows[key]=dict(reference_shape=list(x.shape),candidate_shape=list(y.shape),reference_dtype=str(x.dtype),candidate_dtype=str(y.dtype),exact_equal=exact,max_abs_difference=maximum,allclose_atol_1e12=numerical,differing_elements=different,first_difference_index=first,acceptance_rule='absolute1e-12_rtol0' if reward else 'exact',accepted=accepted)
    accepted=same_keys and all(v.get('accepted',False) for v in rows.values())
    result=dict(status='VERIFIED' if accepted else 'FAILED',same_keys=same_keys,behavior_equal=accepted,reference=str(a.reference),candidate=str(a.candidate),reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256(a.candidate.read_bytes()).hexdigest(),keys=rows,scope='stored arrays only; states/actions/done exact, rewards absolute tolerance1e-12')
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

"""Frozen-test paired statistics; cluster resampling never splits inference seeds."""
import argparse,csv,json,math,hashlib
from pathlib import Path
import numpy as np

def cluster_interval(differences,repetitions=20000):
    matrix=np.asarray(differences,dtype=float)
    means=matrix.mean(axis=1)
    rng=np.random.default_rng(20261128)
    indices=rng.integers(0,len(means),size=(repetitions,len(means)))
    return np.quantile(means[indices].mean(axis=1),[.025,.975]).tolist()

def block_interval(differences,environments,block_size,repetitions=20000):
    if block_size<1:raise ValueError('cluster block size must be positive')
    if len(environments)%block_size:raise ValueError('Environment count not divisible by cluster block size')
    if list(environments)!=sorted(environments) or any(b!=a+1 for a,b in zip(environments,environments[1:])):raise ValueError('Environment seeds must be sorted and consecutive for block resampling')
    matrix=np.asarray(differences,dtype=float)
    if matrix.shape[0]!=len(environments):raise ValueError('Environment/matrix shape mismatch')
    blocks=matrix.reshape(len(environments)//block_size,-1)
    return cluster_interval(blocks,repetitions)

def exact_mcnemar(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',required=True);p.add_argument('--task',default='pusht');p.add_argument('--expected-environments',type=int);p.add_argument('--expected-inference-seeds');p.add_argument('--cluster-block-size',type=int,default=1)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    runs={};latencies={};sources={};paired_rows=[]
    for path in a.root.rglob('summary.json'):
        s=json.loads(path.read_text());ep=path.parent/'episodes.json'
        if s.get('status')!='DONE' or not ep.exists():continue
        if s.get('task','pusht')!=a.task:continue
        request_path=path.parent/'request.json'
        request=json.loads(request_path.read_text()) if request_path.exists() else {}
        candidate=request.get('candidate_id') or s.get('candidate_id') or s.get('method')
        inference=int(s['inference_seed']);records=runs.setdefault(candidate,{})
        for source in (path,ep):sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
        for r in json.loads(ep.read_text()):
            key=(int(r['seed']),inference)
            if key in records:raise ValueError('Duplicate candidate/env/inference '+str((candidate,key)))
            records[key]=r
        calls=path.parent/'calls.csv'
        if calls.exists():
            latencies.setdefault(candidate,[]).extend(float(r['prediction_ms']) for r in csv.DictReader(calls.open()))
            sources[str(calls)]=hashlib.sha256(calls.read_bytes()).hexdigest()
    ref=runs[a.reference];rows=[];mcnemar=[]
    for candidate,records in runs.items():
        if set(records)!=set(ref):raise ValueError('Unmatched test pairs for '+str(candidate))
        envs=sorted({e for e,i in records});inferences=sorted({i for e,i in records})
        if len(records)!=len(envs)*len(inferences):raise ValueError('Unbalanced inference groups')
        if a.expected_environments is not None and len(envs)!=a.expected_environments:raise ValueError('Incomplete expected environment coverage')
        if a.expected_inference_seeds is not None and inferences!=sorted(map(int,a.expected_inference_seeds.split(','))):raise ValueError('Inference seed coverage differs from frozen expectation')
        delta=np.array([[int(records[e,i]['success'])-int(ref[e,i]['success']) for i in inferences] for e in envs])
        score=np.array([[records[e,i]['score']-ref[e,i]['score'] for i in inferences] for e in envs])
        for e in envs:
            for i in inferences:
                paired_rows.append(dict(task=a.task,reference=a.reference,candidate=candidate,environment_seed=e,inference_seed=i,reference_success=bool(ref[e,i]['success']),candidate_success=bool(records[e,i]['success']),success_difference=int(records[e,i]['success'])-int(ref[e,i]['success']),reference_score=ref[e,i]['score'],candidate_score=records[e,i]['score'],score_difference=records[e,i]['score']-ref[e,i]['score']))
        ci=cluster_interval(delta);qci=cluster_interval(score);bci=block_interval(delta,envs,a.cluster_block_size);bqci=block_interval(score,envs,a.cluster_block_size)
        success=sum(int(r['success']) for r in records.values());n=len(records);z=1.95996398454;ph=success/n;den=1+z*z/n
        center=(ph+z*z/(2*n))/den;half=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
        delay=latencies.get(candidate,[])
        rows.append(dict(task=a.task,reference=a.reference,candidate=candidate,environments=len(envs),inference_seeds=','.join(map(str,inferences)),episodes=n,successes=success,success_rate=ph,wilson_low_descriptive=center-half,wilson_high_descriptive=center+half,success_difference=float(delta.mean()),paired_ci_low=ci[0],paired_ci_high=ci[1],score_difference=float(score.mean()),score_ci_low=qci[0],score_ci_high=qci[1],block_cluster_ci_low=bci[0],block_cluster_ci_high=bci[1],block_score_ci_low=bqci[0],block_score_ci_high=bqci[1],independent_blocks=len(envs)//a.cluster_block_size,cluster_block_size=a.cluster_block_size,noninferior_environment_only=bool(ci[0]>=-.05),noninferior=bool(ci[0]>=-.05 and bci[0]>=-.05),p95_pooled_calls_ms=float(np.percentile(delay,95)) if delay else None,p99_pooled_calls_ms=float(np.percentile(delay,99)) if delay else None,bootstrap_unit='environment retaining all inference seeds'))
        rows[-1].update(environment_bootstrap_degenerate=bool(ci[0]==ci[1]),block_bootstrap_degenerate=bool(bci[0]==bci[1]))
        for j,inference in enumerate(inferences):
            wins=int((delta[:,j]>0).sum());losses=int((delta[:,j]<0).sum())
            mcnemar.append(dict(task=a.task,reference=a.reference,candidate=candidate,inference_seed=inference,wins=wins,losses=losses,exact_two_sided_p=exact_mcnemar(wins,losses)))
    for name,data in [('statistical_analysis',rows),('mcnemar_by_inference',mcnemar),('paired_results',paired_rows)]:
        with (a.output/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (a.output/'analysis_manifest.json').write_text(json.dumps(dict(task=a.task,reference=a.reference,input_root=str(a.root),source_sha256=sources,bootstrap_unit='environment retaining inference seeds; consecutive batch block retaining environments and inference seeds',cluster_block_size=a.cluster_block_size,independent_blocks=len(envs)//a.cluster_block_size,decision_rule='noninferior iff environment CI lower and block CI lower both >= -0.05',bootstrap_repetitions=20000,noninferiority_margin=-.05,latency_scope='pooled raw synchronized batch adapter calls; not single robot latency'),indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(rows));means=np.array([r['success_difference'] for r in rows]);low=np.array([r['block_cluster_ci_low'] for r in rows]);high=np.array([r['block_cluster_ci_high'] for r in rows]);ax.errorbar(x,means,yerr=[means-low,high-means],fmt='o');ax.axhline(-.05,color='red',linestyle='--');ax.set_xticks(x,[r['candidate'] for r in rows],rotation=20);ax.set_ylabel('Paired success difference; batch-block95% CI');ax.set_title(f'{len(envs)//a.cluster_block_size} independent blocks of {a.cluster_block_size} environments; all inference seeds retained');fig.tight_layout();fig.savefig(a.output/'independent_paired_ci.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for row in rows:
        if row['p95_pooled_calls_ms'] is not None:
            ax.scatter(row['p95_pooled_calls_ms'],row['success_rate']);ax.annotate(row['candidate'],(row['p95_pooled_calls_ms'],row['success_rate']),xytext=(5,5),textcoords='offset points')
    ax.set_xlabel('Pooled synchronized batch adapter P95 (ms)');ax.set_ylabel('Success rate');ax.set_title('Frozen test; differing feedback frequencies must remain explicit');fig.tight_layout();fig.savefig(a.output/'independent_quality_latency.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()

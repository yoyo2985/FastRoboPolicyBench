"""CPU-only, provenance-preserving report for an acceleration sweep.

python -m reproductions.acceleration_methods.roster_report --root RUNS --output REPORT
Missing observations remain blank; statistics and media runs are never pooled.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_json(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def csv_write(path, rows, fields):
    # Extra source fields are kept as JSON columns instead of silently discarded.
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def load_calls(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def known_sum(rows, key):
    values = [number(row.get(key)) for row in rows]
    return sum(values) if values and all(v is not None for v in values) else None


def build(root, output):
    root, output = Path(root), Path(output)
    if not root.is_dir():
        raise FileNotFoundError(root)
    output.mkdir(parents=True, exist_ok=True)
    runs, episodes, media, metrics, costs, raw_calls = [], [], [], [], [], []
    for path in sorted(root.glob('**/statistics/summary.json')):
        if any(part.startswith('_failed') for part in path.relative_to(root).parts):
            continue
        summary = read_json(path)
        directory = path.parent
        run_dir = directory.parent
        run_id = run_dir.relative_to(root).as_posix()
        method = summary.get('method', run_dir.name)
        calls = load_calls(directory / 'calls.csv')
        raw_calls.extend(dict(call, run_id=run_id) for call in calls)
        times = [number(r.get('prediction_ms')) for r in calls]
        times = [v for v in times if v is not None]
        raw_episodes = read_json(directory / 'episodes.json', [])
        if isinstance(raw_episodes, dict):
            raw_episodes = raw_episodes.get('episodes', [])
        chunk = summary.get('action_chunk', summary.get('execution', {}).get('action_chunk'))
        offered = {number(r.get('actions_offered')) for r in calls} - {None}
        if chunk is None and len(offered) == 1:
            chunk = offered.pop()
        row = dict(run_id=run_id, method=method, status='VERIFIED' if summary.get('status') in ('DONE','VERIFIED') else summary.get('status'),
                   scope=summary.get('scope', 'observed_development_only'), C=chunk,
                   batch=summary.get('rollout_batch'), checkpoint_sha256=summary.get('weight_sha256',summary.get('checkpoint_sha256')),
                   seed_start=summary.get('seed_start'), seed_end=summary.get('seed_end'),
                   inference_seed=summary.get('inference_seed'), gpu=summary.get('gpu'),
                   torch=summary.get('torch'), timing_scope=summary.get('timing_scope'),
                   source_file=str(path), summary_json=json.dumps(summary, ensure_ascii=False))
        runs.append(row)
        for slot, ep in enumerate(raw_episodes):
            episodes.append(dict(run_id=run_id, episode_id=ep.get('episode_id', slot),
                seed=ep.get('seed'), batch_slot=ep.get('slot', slot), success=ep.get('success'),
                score=ep.get('score'), steps=ep.get('steps'), first_success_step=ep.get('first_success_step'),
                source_file=str(directory / 'episodes.json'), episode_json=json.dumps(ep, ensure_ascii=False)))
        total_ms = sum(times) if times else None
        executed = known_sum(calls, 'actions_executed')
        counts = [number(r.get('nfe')) for r in calls]
        counts = [v for v in counts if v is not None]
        # Do not infer original-network calls from NFE: students have their own NFE.
        original = summary.get('original_dp_unet_calls', summary.get('original_unet_calls'))
        if original is None:
            original = known_sum(calls, 'original_dp_unet_calls')
        metric = {key: row[key] for key in ('run_id', 'method', 'status', 'scope', 'C', 'batch', 'source_file')}
        metric.update(success=summary.get('success_count'), episodes=summary.get('episodes', len(raw_episodes) or None),
            success_rate=summary.get('success_rate'), mean_score=summary.get('mean_score'),
            decision_p50_ms=percentile(times, 50), decision_p95_ms=percentile(times, 95),
            decision_p99_ms=percentile(times, 99), decision_max_ms=max(times) if times else None,
            cumulative_model_ms=total_ms, actual_executed_actions=executed,
            model_ms_control=total_ms/executed if total_ms is not None and executed else summary.get('amortized_ms_per_executed_control'),
            wall_seconds=summary.get('evaluation_wall_seconds'), nfe_total=known_sum(calls, 'nfe'),
            nfe_min=min(counts) if counts else None, nfe_max=max(counts) if counts else None,
            original_dp_unet_calls=original, online_teacher_calls=summary.get('online_teacher_calls'),
            full_dp100_plans=(sum(v==100 for v in counts) if original else 0) if original is not None else None,
            gpu_peak_bytes=summary.get('peak_cuda_allocated_bytes'))
        metrics.append(metric)
        index_path = run_dir / 'media_index_verified.json'
        if not index_path.exists():
            index_path = run_dir / 'media_index.json'
        index = read_json(index_path, [])
        if isinstance(index, dict):
            index = index.get('media', index.get('videos', []))
        for item in index:
            media.append(dict(run_id=run_id, seed=item.get('seed'), batch_slot=item.get('slot'),
                path=item.get('path'), sha256=item.get('sha256'), cover=item.get('cover'), fps=item.get('fps'),
                behavior_equal_to_statistics=item.get('behavior_equal_to_statistics'),
                verification=item.get('verification'), source_file=str(index_path),
                media_json=json.dumps(item, ensure_ascii=False)))
    for family in ('mip', 'flow', 'psd', 'mf'):
        path = root / family / 'manifest.json'
        manifest = read_json(path)
        if manifest is None:
            continue
        seconds = number(manifest.get('training_seconds'))
        costs.append(dict(method=family, status=manifest.get('status'), actual_updates=manifest.get('actual_updates'),
            training_seconds=seconds, training_gpu_hours=seconds/3600 if seconds is not None else None,
            peak_cuda_allocated_bytes=manifest.get('peak_cuda_allocated_bytes'),
            source_file=str(path), manifest_json=json.dumps(manifest, ensure_ascii=False)))
    for method, status in [('ConsistencyPolicy', 'NOT_AVAILABLE'), ('OneDP', 'NOT_AVAILABLE'),
                           ('3DFlowPolicy', 'NOT_AVAILABLE'), ('BC-RNN', 'HISTORICAL_ONLY'),
                           ('ACT', 'HISTORICAL_ONLY'), ('StreamingDP', 'HISTORICAL_ONLY')]:
        metrics.append(dict(method=method, status=status))
    tables = {'runs': runs, 'episodes': episodes, 'media': media, 'benchmark_metrics': metrics, 'training_costs': costs, 'calls': raw_calls}
    defaults = {'runs': ['run_id','method','status','source_file'], 'episodes': ['run_id','seed','success','score'],
                'media': ['run_id','seed','path','verification'], 'benchmark_metrics': ['method','status'],
                'training_costs': ['method','status','actual_updates','training_seconds','training_gpu_hours'],
                'calls': ['run_id']}
    for name, rows in tables.items():
        fields = list(dict.fromkeys(defaults[name] + [k for row in rows for k in row]))
        csv_write(output / (name + '.csv'), rows, fields)
    def show(v):
        return '' if v is None else str(round(v, 5) if isinstance(v, float) else v)
    lines = ['# Acceleration sweep: protocol-separated comparison', '',
        'Scope: development seeds 13600000–13600009 and independently preregistered groups are separated below; batch10 is required for a directly matched comparison. '
        'C2 and C8 remain separate. CSV source paths and raw JSON preserve provenance. '
        'VERIFIED means actually evaluated, not that quality targets passed. Independent aggregates and paired uncertainty are in independent_results.md.', '',
        'Decision percentiles include every statistics call, including startup. ms/control divides synchronized '
        'batch model time by actual actions across the batch; it is not single-environment latency. '
        'Wall time includes non-model work and is not separately measured simulator time. '
        'Training hours are manifest loop wall time /3600, not kernel-only time. Missing values are unknown, never zero.', '',
        ]
    for scope,title in [('observed_development_only','Observed development'),('independent_frozen_test','Independent groups (aggregate separately)'),(None,'Unavailable or historical-only')]:
        lines += ['', '## '+title,'','|Run / method|Status|C|Batch|Success / episodes|Score|P95 ms|ms/control|Wall s|',
                  '|---|---|---|---|---|---|---|---|---|']
        for m in metrics:
            if m.get('scope')!=scope:continue
            result = '' if m.get('success') is None else f"{m['success']}/{m.get('episodes', '')}"
            lines.append('|'+ '|'.join(show(x) for x in (m.get('run_id',m['method']),m['status'],m.get('C'),
                m.get('batch'),result,m.get('mean_score'),m.get('decision_p95_ms'),m.get('model_ms_control'),m.get('wall_seconds'))) +'|')
    lines += ['', f'Discovered {len(runs)} statistics runs, {len(episodes)} episode records, {len(media)} media entries.',
        'No media/recording timings are pooled into statistics. An index without verified behavior parity is merely indexed, '
        'not asserted equivalent. Missing methods are not evaluated as random networks. Historical-only methods are not '
        'pooled with current sweep statistics. Actual training updates are read from manifests, never assumed to be 10000.', '',
        'Protocol checks (review before drawing conclusions):']
    for run in runs:
        problems = []
        if run['batch'] != 10: problems.append('batch not verified as 10')
        if run['scope']=='observed_development_only' and (run['seed_start'] != 13600000 or run['seed_end'] != 13600009):
            problems.append('seed range not verified in summary; inspect episodes')
        lines.append(f"- {run['run_id']}: " + ('; '.join(problems) if problems else 'batch/range matched'))
    (output / 'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.output)


if __name__ == '__main__':
    main()

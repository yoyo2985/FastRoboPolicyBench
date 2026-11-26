"""Summarize one measured short run; diagnostic training plots, not paper claims."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True, help='Fresh frozen Fast DP run directory')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    train, valid = read_lines(a.run/'train.jsonl'), read_lines(a.run/'validation.jsonl')
    manifest = json.loads((a.run/'manifest.json').read_text())
    summary = json.loads((a.evaluation/'statistics/summary.json').read_text())
    episodes = json.loads((a.evaluation/'statistics/episodes.json').read_text())
    reference = json.loads((a.reference/'summary.json').read_text())
    reference_rows = {r['seed']: r for r in json.loads((a.reference/'episodes.json').read_text())}
    paired = [dict(seed=r['seed'], mip_success=r['success'], fast_success=reference_rows[r['seed']]['success'],
                   mip_score=r['score'], fast_score=reference_rows[r['seed']]['score'],
                   score_difference=r['score']-reference_rows[r['seed']]['score']) for r in episodes]
    for name, rows in [('training_metrics', train), ('validation_metrics', valid), ('per_scenario', episodes),
                       ('paired_fast_dp', paired)]:
        fields = [k for k,v in rows[0].items() if not isinstance(v, (list, dict))]
        with (a.output/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader(); writer.writerows(rows)
    calls = list(csv.DictReader((a.evaluation/'statistics/calls.csv').open()))
    times = [float(row['prediction_ms']) for row in calls]
    summary.update(decision_p99_ms=float(np.percentile(times, 99)), decision_max_ms=max(times),
                   cumulative_prediction_ms=sum(times), training_seconds=manifest['training_seconds'],
                   actual_training_updates=manifest['actual_updates'])
    (a.output/'measured_summary.json').write_text(json.dumps(summary, indent=2))
    # Exploratory diagnostics only: all observations are retained, no smoothing.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, traces, ylabel, log in [
        ('training_loss', [('Official scaled MIP loss', train, 'loss')], 'Scaled objective (25-update mean)', True),
        ('validation_mse', [('Full valid horizon', valid, 'validation_masked_mse'),
                            ('Execution positions 1:3', valid, 'execution_first2_mse')], 'Normalized action MSE', False),
        ('learning_rate', [('AdamW learning rate', train, 'lr')], 'Learning rate', False),
    ]:
        fig, ax = plt.subplots(figsize=(6, 3.7))
        for label, rows, key in traces:
            ax.plot([r['step'] for r in rows], [r[key] for r in rows], label=label, linewidth=1.5)
        if log:
            ax.set_yscale('log')
        ax.set(xlabel='Optimizer updates', ylabel=ylabel, title='MIP short training — one run')
        ax.legend(frameon=False); ax.spines[['right', 'top']].set_visible(False)
        fig.tight_layout(); fig.savefig(a.output/(name+'.png'), dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.7))
    for label, data, color in [('MIP-2/C8', summary, '#487ba1'), ('Fast DP-20/C8', reference, '#a16b48')]:
        x, y = data['amortized_ms_per_executed_control'], data['success_rate']
        low, high = data['wilson_95']
        ax.errorbar(x, y, yerr=[[y-low], [high-y]], fmt='o', color=color, capsize=4)
        ax.annotate(label, (x,y), xytext=(8,8), textcoords='offset points', fontsize=9)
    ax.set(xscale='log', xlim=(.2, 12), ylim=(0, 1),
           xlabel='Model ms / executed control (batch10 amortized)',
           ylabel='Success fraction; Wilson 95% interval', title='Observed development only — 10 paired scenes')
    ax.spines[['right', 'top']].set_visible(False)
    fig.tight_layout(); fig.savefig(a.output/'development_tradeoff.png', dpi=160); plt.close(fig)
    best = min(valid, key=lambda row: row['validation_masked_mse'])
    report = f'''# MIP / Push-T 首轮真实GPU短训结果

## VERIFIED：训练及功能

- GPU：{manifest['gpu']}；Torch {manifest['torch']}；FP32 eager、batch64。
- 实际完成{manifest['actual_updates']} updates，训练循环墙钟{manifest['training_seconds']:.2f}秒（含验证/部分checkpoint IO；不包含环境安装/数据预加载/完整任务耗时），约{manifest['training_seconds']/3600:.4f} GPU占用小时，非GPU kernel纯时间。
- 峰值分配显存{manifest['peak_cuda_allocated_bytes']/2**20:.1f} MiB；参数{manifest['parameters']:,}。
- 最佳验证checkpoint：{best['step']}；Masked MSE {best['validation_masked_mse']:.6f}，前两个执行位置MSE {best['execution_first2_mse']:.6f}。
- 真实随机种子为训练入口固定42；作者config.seed默认0在本适配入口中不用于设置随机数，不能当真实训练seed。
- 训练/验证episode ID和数据/正常器/源码SHA256保存在manifest；不是作者默认数据划分。
- 100步保存后恢复model/EMA/AdamW/cosine/RNG/样本排列与位置，调度总长仍为3000。完整精确数值等价性未与另一条未中断训练逐步比较。

## VERIFIED：开发闭环（不代表独立测试）

- 种子13600000–13600009、batch10、C{summary['action_chunk']}、最多300控制步，使用冻结成功阈值和模拟器。
- 成功{summary['success_count']}/10，平均得分{summary['mean_score']:.6f}；Wilson95% {summary['wilson_95']}。
- 同步batch10决策P95 {summary['prediction_ms_all_calls']['p95']:.3f}ms；P99 {summary['decision_p99_ms']:.3f}ms；最大（含启动）{summary['decision_max_ms']:.3f}ms。
- 模型时间/实际执行控制步{summary['amortized_ms_per_executed_control']:.4f}ms，是batch10摊分，不是单环境决策延迟。
- 整组评估墙钟{summary['evaluation_wall_seconds']:.3f}秒；每决策动作网络2次、编码器1次；旧DP/教师在线0次。
- 没有周期DP100刷新。主评估使用不渲染运行；视频运行的耗时不能替代主评估耗时。

## PARTIAL：复现和性能结论

这是官方核心方法+本项目数据/正常器/窗口适配的3000步短训，不是论文完整复现或收敛证明。采用默认简化MIP loss/sampler成对版本；保留端点重复的全episode窗口，比作者只允许pad_after7的窗口包含更多末尾位置。未改变历史基线。

本轮另行复测冻结Fast20/C8：{reference['success_count']}/10、平均{reference['mean_score']:.6f}、P95 {reference['prediction_ms_all_calls']['p95']:.3f}ms、模型ms/实际控制步{reference['amortized_ms_per_executed_control']:.4f}、整组{reference['evaluation_wall_seconds']:.3f}秒。两者同卡/同batch/C/种子和冻结评估器，分别运行；共享资源及启动状态未强制一致，没有进行同进程交替计时。逐场景配对差异见paired_fast_dp.csv。

本轮MIP速度更快但质量较差，没有形成对Fast DP的全面/Pareto支配；只凭小样本、低离线MSE或低NFE不能证明算法优化成功。

本次预算到此停止，不根据10个已观察场景反复调参，也不自动开始另一轮长训。先检查逐场景轨迹，再决定是否值得增加预算或修正数据/训练协议。
'''
    (a.output/'result.md').write_text(report, encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

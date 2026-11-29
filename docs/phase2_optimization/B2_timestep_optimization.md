# B2 去噪时间步分布优化

状态：**DEVELOPMENT_ONLY**。证据快照为 `reports/phase2_optimization/live_snapshot_20261129c/runs/phase2_optimization/`，配对分析为 `reports/phase2_optimization/paired_development_20261129c/`。Push-T state、RTX3090、batch10、FP32 eager、推理种子42，沿用原成功标准与300控制步上限。P95为同步整批决策等待，不能除以batch后称单机器人延迟。所有开发选择均不构成独立测试证据。

## 问题与实现

相同NFE是否能通过噪声阶段重分配改善动作质量？实现为项目确定性epsilon-DDIM适配，不是单纯替换时间步数组。对实际网格相邻项 t→s，使用 x0=(x_t−sqrt(1−α_t)ε)/sqrt(α_t)，将x0裁剪到[-1,1]，再用 x_s=sqrt(α_s)x0+sqrt(1−α_s)ε。最后一步使用α_s=1，eta=0，不用裁剪x0重新计算ε。旧diffusers0.11.1固定stride实现不能直接用于任意网格。

网格分布为uniform、quadratic、cosine、log-SNR；legacy端点为(N−1)floor(100/N)，N=6时80、N=10时90；full端点99。整数网格经约束舍入保证严格下降、无重复、终点0；真实数组和前驱数组保存在每组scheduler.json。uniform逐步输出与官方DDIM精确一致的CPU门禁先于GPU评估；初版log-SNR整数去重上溢已留失败记录并修正边界。

## 实际配置与320回合结果

2端点×4分布×2NFE×20场景，共320回合；每配置两组batch10、开发种子28112800–28112819。

|端点/分布/NFE|回合|成功|均分|两批P95平均ms（非合并分位数）|
|---|---:|---:|---:|---:|
|full_cosine_10|20|9|0.8029|120.38|
|full_cosine_6|20|8|0.8039|65.33|
|full_logsnr_10|20|6|0.8058|106.53|
|full_logsnr_6|20|8|0.8319|63.15|
|full_quadratic_10|20|9|0.8765|112.82|
|full_quadratic_6|20|2|0.8446|63.37|
|full_uniform_10|20|9|0.8008|105.26|
|full_uniform_6|20|11|0.8373|66.49|
|legacy_cosine_10|20|9|0.8573|109.58|
|legacy_cosine_6|20|9|0.8593|67.90|
|legacy_logsnr_10|20|10|0.8569|117.40|
|legacy_logsnr_6|20|5|0.8496|68.86|
|legacy_quadratic_10|20|8|0.8541|108.91|
|legacy_quadratic_6|20|5|0.8389|64.72|
|legacy_uniform_10|20|14|0.8616|111.11|
|legacy_uniform_6|20|10|0.8668|63.51|

## 判断、负结果与边界

legacy uniform10为14/20，仍是本轮开发最佳；full uniform6为11/20，legacy uniform6为10/20。非均匀分布没有显示稳定超越已有uniform10的证据，因此未为凑预算继续大网格搜索。full与legacy改变起点噪声范围，不能把差异全部归功于网格密度。20场景小样本、筛选多配置且缺独立复测，不宣称等效或最优。B2没有提供每决策高质量教师前缀误差的完整标注，不据此声称哪个噪声阶段具有已证实因果重要性。

复现入口：`python -m reproductions.phase2_optimization.spacing_smoke`，通过后 `spacing_eval --spacing uniform|quadratic|cosine|logsnr --endpoint legacy|full --nfe 6|10 ...`；320回合序列见spacing_sweep.sh。官方公式来源：[diffusers v0.11.1 DDIM](https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddim.py)。

## 复现与来源SHA

运行请求见各目录 `request.json`，原始结果为 `summary.json/episodes.json/calls.csv`。配对JSON保存双方三类源文件SHA，不能用当前源码SHA冒充当时版本。


B2部分历史summary未附运行时source_provenance；其版本边界以独立source_hashes、scheduler配置和启动时CPU门禁记录交叉核查，当前文件SHA不作为历史运行证明。

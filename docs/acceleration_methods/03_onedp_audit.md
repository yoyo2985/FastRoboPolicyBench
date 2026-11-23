# OneDP 可复现性审计（2026-11-23）

结论：**BLOCKED / NOT_AVAILABLE（本仓库算法复现）**。完成作者发布渠道的实际访问、链接提取与论文核查；未定位到可确认由作者发布的可执行 OneDP 代码。因此没有伪写近似蒸馏损失、没有生成随机学生闭环成绩，也没有启动训练。此结论是“本次核查未找到”，不声称证明全网不存在源码。

## 原始来源与锁定范围

- 论文：*One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation*，ICML 2025，[PMLR 267](https://proceedings.mlr.press/v267/wang25ba.html)。这是正式出版信息；方法细节同时核对[作者预印本 v1 §2](https://arxiv.org/html/2410.21257v1)，不能保证与最终版本逐字一致。
- [NVIDIA 作者项目页](https://research.nvidia.com/labs/cosmos-lab/onedp/)：原 `labs/dir/onedp/` 已迁移到此地址。
- [第一作者主页](https://zhendong-wang.github.io/)：该论文的 Code 按钮仍指向 NVIDIA 项目页，不是可执行仓库。
- **VERIFIED**：实际下载当前项目页，提取到的 GitHub 链接为0。论文页的 GitHub 链接属于 PMLR 出版站维护，不是算法实现。作者主页其他论文的源码链接不能当作 OneDP 代码。
- 官方代码 commit：**UNKNOWN / 不适用**；代码许可证：**UNKNOWN**；官方 OneDP 预训练权重：**UNKNOWN**。没有捏造版本或许可证。
- 检索出现的 `aminamazlin/onestep-diffusionpolicy` 明确自称第三方 re-implementation，页面提示配置尚未补齐；没有纳入官方复现，不运行或分发其代码。

网络探测原件位于 `reports/acceleration_methods/onedp/source_probe_20261123a/`：3个HTML、`probe.json`、页面SHA256及所有链接。独立探测脚本实际执行成功，非算法前向测试。

## 方法和三个网络的关系

**VERIFIED（论文/项目页，而非本工程实测）**：预训练策略提供冻结的目标score；单步生成器输出动作；另一个生成器score网络估计生成分布。蒸馏训练需要后两者，目标由扩散链上的分布匹配给出。部署仅需生成器。DDPM epsilon预测在论文推导中可转换为score，不要求把现有教师强行标成EDM。OneDP-D和OneDP-S不能随意混为同一训练目标。

本地教师收据确认Push-T EMA为20维观察、2维动作、horizon16、执行首索引1、原chunk8，SHA256 `8a8d19eda1185340d6f7983ff02eaba6e45a38222f82a34d53f0ab0e584459e2`。本工程采用低维inpainting，与作者图像条件策略不是已经验证相同的输入参数化：不能只换checkpoint路径就声称蒸馏兼容。

## 八项兼容性与成本回答

|问题|结论|证据级别|
|---|---|---|
|在线需要DP-100吗|论文部署不需要；本工程没有部署实例|VERIFIED（论文），NOT_AVAILABLE（本工程）|
|需重新训练教师吗|论文使用预训练DP；本地是否可直接复用需验证条件与score定义，尚不能保证免重训|PARTIAL|
|能复用现有checkpoint吗|epsilon到score的数学入口存在；权重结构、低维inpainting、正常器和EMA尚无官方源码验证|PARTIAL|
|支持Push-T低维吗|未核实官方低维Push-T配置、环境或数据接口|UNKNOWN|
|能保留horizon/C吗|原则上生成同长度动作后切片，但horizon16、index1及C2/C8尚未接入测试|PARTIAL（可行性推断）|
|理论在线前向数|论文单次生成器前向1；教师与辅助score仅训练时使用，本地计数未验证|VERIFIED（论文）|
|与Fast DP不同吗|是分布蒸馏得到生成器，不是把同一个冻结U-Net采样步数改小|VERIFIED（方法定义）|
|训练/显存/部署成本|本次实际训练GPU小时0；训练峰值显存、耗时、参数量、本地延迟均UNKNOWN，不能引用论文比例代替测量|VERIFIED（未训练），UNKNOWN（资源估计）|

## P2/P3状态与停止依据

|步骤|状态|原因|
|---|---|---|
|作者发布渠道探测|VERIFIED|实际网络请求、链接列表和哈希已保存|
|独立算法环境|NOT_AVAILABLE|未定位可锁定的官方代码/依赖清单|
|官方数据加载、前后向、保存重载|BLOCKED|缺少已核实的官方训练实现|
|统一Push-T接口与闭环|NOT_AVAILABLE|没有训练完成且来源清楚的学生策略|
|短程训练|NOT_STARTED|本轮不以自制近似损失冒充复现|

建议保留该路线为来源阻碍，而不是为了填表实现一个同名MLP。若后续找到作者发布仓库，应先固定commit/许可证并逐项验证score转换、网络初始化、辅助score训练与inpainting约束，再申请一次明确预算的短程测试。

## 可复现命令

仓库根目录：

```powershell
.venv/cps-sdp/Scripts/python.exe -m reproductions.acceleration_methods.onedp_source_probe --output reports/acceleration_methods/onedp/source_probe_NEW_TAG
```

输出目录拒绝覆盖。此命令只核查公开来源，不训练或冒充OneDP推理。

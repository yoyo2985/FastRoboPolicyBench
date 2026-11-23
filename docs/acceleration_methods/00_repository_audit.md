# 四路线仓库审计（2026-11-23）

起点commit `490b3bf`，本地 `opt/student-policy-acceleration` 起始工作树干净。根PROJECT_MEMORY与README已读取。原始DP/Fast DP/STEP/RTI/New12已存在，冻结评估器不修改。新增目录docs/reports/runs下acceleration_methods，各路线分目录。

本轮随后新建独立分支 `opt/public-policy-acceleration`，fetch核对远端后没有合并或改动历史分支。四子代理分工完成，受并发上限先三路线调查，之后独立RTI复核；主代理串行调度GPU1的六个参考评估。其他代理实际未占服务器GPU。

服务器gnode1，4×RTX3090 24576MiB，检查时全空闲。正式个人环境Python3.12.16、torch2.5.1+cu121、torch CUDA12.1；驱动此前已验证580.126.09。服务器Git HEAD10cb2d3加此前适配文件，不能冒充本地最新commit；记录实际源码文件及哈希。主代理GPU1基线，CP可用GPU2、Flow可用GPU3，其余先CPU。训练最多每路线一次短预算，不启动并发长训。

教师 `checkpoints/cps_repro/pusht-train0-ema.ckpt` SHA256 `8a8d19eda1185340d6f7983ff02eaba6e45a38222f82a34d53f0ab0e584459e2`；数据 `datasets/cps_repro/pusht-official.zip` SHA256 `63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9`。本轮远端sha256sum复核一致，正常器由EMA严格加载，不重新拟合。示范以episode_split(seed42,val_ratio0.1)固定拆分。

Push-T：obs20、action2、两帧观察、prediction horizon16，执行起点 `n_obs_steps-int(oa_step_convention)=1`，未来15步。历史不足时复用首观察，episode reset清空；推理入口seed_inference(42)，不能将FrozenPolicy.reset本身误认为会设置torch种子。最大300步、环境done终止，分数为最大奖励，达到1才成功。C为实际执行动作长度，不等同NFE。

已有RTI官方reproduce源码锁定2310c05f85c7eeabce9c31ee961ad0c7aac44fb6，既有load_baseline(method=rti)可直接运行。STEP暂停，不新增STEP训练。其他路线是否有可用官方代码/兼容教师由独立审计确认，未实现方法不可注册为可用。

统一开发场景13600000–13600009，已观察；batch10、eager、GPU1、同步adapter predict计时，含归一化与IO，仿真单独属于wall；无CUDA Graph，不与历史Graph速度直接算加速比。核对原始summary后，之前试训DP100为13000000–13000009，5/10；不能拿它冒充本轮136场景基线。本轮独立新目录运行DP100/RTI及其余参考，避免混用场景、接口和计时字段。

VERIFIED：资产和接口审计、GPU可用性；PARTIAL：四路线完整可复现性。独立50场景仅在方法通过开发筛选并冻结后启动，不为凑算法使用随机学生成绩。

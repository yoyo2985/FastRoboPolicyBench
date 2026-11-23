# STEP 最小复现（PARTIAL）

官方源码 `https://github.com/Kimho666/STEP`，锁定提交 `0a95f2c34a5e37013f9aa047e4be258de16b616b`，根许可证 MIT。未修改上游；其中 VAE 文件另有 NVIDIA I2SB 许可声明，当前测试仅使用 Transformer，不复制该文件进入本项目。

README 的 step_predictor/step_diffusion 等路径在此提交不存在；真实路径为：

- `model/action_predictor/action_predictor_transformer.py`：Transformer，历史动作和当前观察编码后交叉注意力生成动作。
- `policy/action_predictor_lowdim_policy.py`：归一化、零历史初始化、预测后反归一化。
- `policy/enhanced_diffusion_unet_lowdim_policy.py`：在 scheduler 第一个采样时间处加噪，循环选定步数；不是直接把干净预测送入末端2步。
- `policy/combined_inference_policy.py`：将上一轮完整扩散 action_pred 回馈；此历史语义与数据集过去专家动作段不同，须量化适配。
- `dataset/action_predictor_dataset.py`：Push-T专用数据集取序列过去段，通用wrapper有用当前动作构造prev_action的选项，不能未经时间泄漏审计直接采用。

关键适配门槛：原DP的 inpainting 动作/观察拼接维度、oa_step_convention、EMA正常器、动作切片必须保持；官方低维 predictor 直接切最前C步，不能据此替换原DP的动作下标。官方README提到扰动，尚未核实低维实际实现与论文完全一致，不标记为已复现。

## 第一项功能测试

```powershell
.venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.step_smoke --upstream third_party/step-official --device cpu --output runs/next_optimization/step_smoke_cpu_20261123a
```

先安装 `torch-ema==0.3`（包初始化间接导入VAE而需要它）。CPU测试通过：官方默认256宽、4层、8头预测器，5,804,546参数；输入obs[2,2,20]、历史[2,8,2]，输出[2,16,2]；一次合成MSE=1.505293369293213，反向梯度有限，AdamW更新后保存/严格重载输出逐值一致。结果与合成权重在上述run目录。该损失不是训练质量证据。

本地 CUDA 尝试返回 No CUDA GPUs are available，未生成成功结果。远端GPU测试命令（安装完成后）：

```bash
cd ~/storage2/projects/frpb_20261123
CUDA_VISIBLE_DEVICES=1 ~/storage2/frpb_env_20261123/bin/python -m reproductions.optimization.step_smoke --upstream ~/storage2/projects/step_official_20261123 --device cuda --output runs/next_optimization/step_smoke_gnode1_20261123a
```

下一步须完成环境及上述GPU测试、匹配公开EMA与demo哈希，再实现过去已执行动作的无泄漏数据构造、正常器共用和combined推理；不能把当前合成检查点用于正式评价。论文方法细节完整核对及扰动实现审计仍待完成。

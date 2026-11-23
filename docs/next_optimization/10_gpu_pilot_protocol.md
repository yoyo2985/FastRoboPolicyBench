# GPU pilot A 协议冻结 v1

本轮先执行A类完整数据短程训练，不是最终质量验收。官方STEP提交固定0a95f2c34a5e37013f9aa047e4be258de16b616b。

控制时刻t：obs=[t-1,t]，历史=[t-16,...,t-1]，预测16槽=[t-1,...,t+14]。执行索引1、2对应a_t、a_(t+1)。初始缺失历史在归一化后置零；回合独立，目标超出轨迹范围的槽不计损失。推理保存已实际发出的动作，reset清空全部历史。Push-T无夹爪。B类上一轮完整预测计划不在本轮A训练中替代历史；B必须另建由冻结生成器或学生回放产生的缓存数据，并记录生成器版本、规划步距和观察索引。

配置：128维、2块、8头、history16、batch64、AdamW lr1e-4/wd1e-4、梯度裁剪1、warmup500+cosine、有效位置Masked MSE。先3个完整epoch，max_batches=0；固定seed42、按episode拆分10%验证。3轮预算仅为pilot；后续长训使用新标签与单独冻结配置，不悄悄延长本轮cosine周期。

归一化使用冻结EMA；teacher和demo哈希沿用已验证receipts。源码哈希由训练manifest记录。独立测试种子不参与训练或早停。

推理候选暂不据pilot损失选择。当前发布增强采样器的DDIM2实际训练索引[50,0]，DDIM4为[75,50,25,0]，eta0；初始化为sqrt(alpha_bar[t0])*predictor + sqrt(1-alpha_bar[t0])*noise，SNR=alpha_bar/(1-alpha_bar)。这不是末端2/4个训练索引。尚须导出具体alpha/SNR及与低噪声候选的对照，不能混算。

本协议不声称B/C消融、checkpoint恢复验证、收敛、warm-start收益或闭环比较已完成。旧两batch权重不参与本轮训练结果。

# 最小功能验证

RTI：已有完整适配，独立CPU严格加载/源码复核通过，新增GPU正式开发回合10个，不重复包装算法。

Consistency：官方CTM core前后向、一次AdamW、strict重载通过；loss为输出平方均值的结构梯度测试，不是官方蒸馏目标，不能称CP训练成功。完整policy导入缺pytorch3d等环境依赖，EDM教师未建立。

OneDP：作者渠道探测实际运行，尚无可锁定官方算法代码；没有算法张量测试。

FlowPolicy：官方点云encoder+一致性CFM损失前后向、一次AdamW、checkpoint重载通过；合成随机数据，小网络，没有真实Push-T或官方仿真闭环。

CP/OneDP/Flow的P2全链路尚未通过，正式闭环均NOT_AVAILABLE，不用随机权重补表。未建立全新完整官方隔离仿真环境；已有项目隔离环境只用于CPU模块验证，详见各审计。

# UNet++ 论文—代码初步审计（2026-12-07）
基线 commit：e9153d4243e7bb67880c380ce803b176c81476f1。
参考 EMCAD tree：95073da7dd511e2e1f874fa105f4c0e5ea741447（只读）。
官方仓库：https://github.com/MrGiovanni/UNetPlusPlus
正式论文：2018 DLMIA https://pmc.ncbi.nlm.nih.gov/articles/PMC7329239/；2020 IEEE TMI https://doi.org/10.1109/TMI.2019.2959609。

## 核心差异
- PyTorch README 的实际示例为 Task003_Liver / 3d_fullres / 5 fold，并没有原作者固定 Synapse 18/12 的实验命令。新增 Synapse 属于明确标记的 2D 适配，不是作者报告复现。
- generic_UNetPlusPlus.py forward 固定六级编码、五级嵌套，必须保持五次下采样；官方类原样使用，不修改结构。
- TrainerV2 采用 InstanceNorm、LeakyReLU、卷积下采样、转置卷积上采样；SGD 0.01/momentum .99/Nesterov/weight decay 3e-5/poly LR/1000 epochs/clip 12。原始计划依赖数据集，不伪造 Synapse 专属参数。
- P1：论文强调多头深监督，而当前官方 MultipleOutputLoss2 实际只计算 x[-1] 的损失，forward 元组的第一项为最深头；该差异保留，不宣称所有头都有直接监督。推理用 do_ds=False 最深头。
- P0 风险：测试集排名、Top-N 属于测试集参与模型选择，即使没有反向传播也不能称为无偏测试。明确区分探索性结果；可关掉监测和 Top-N。
- P1：官方评价 metrics.py 假阳性 Dice=0，双方为空 Dice=NaN，任一侧空的 HD95=NaN；EMCAD 旧口径假阳性 Dice=1/HD95=0。默认 author；emcad 是单独显式兼容口径，不可混报。
- 待完成：官方其他数据集实际适配、原始论文全参数逐项审计、每行200字注释、5000字学习文档、推理耗时/复杂度全面统计和真实GPU验收。

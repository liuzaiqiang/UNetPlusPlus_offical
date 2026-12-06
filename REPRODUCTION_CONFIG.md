# 复现配置
Synapse 是新增对比实验协议。默认 224×224、batch=2（未实测显存，非作者 Synapse 参数）、基础特征30、1000轮、SGD/poly LR。训练采用 EMCAD 同类切片增强和 resize，完整遍历训练列表而非 nnU-Net 原始固定迭代生成器；这是明确的适配差异。
无必需预训练权重；使用原作者 He 初始化，不下载其他模型权重。默认独立 conda env unetplusplus，Python3.10 / Torch2.5.1 cu121，需验证依赖及 CUDA。
默认 METRIC_PROTOCOL=author，非作者 Synapse 报告结果。完整病例级逐器官三维评价，先病例后器官平均（忽略无定义项并记录有效计数）；HD95/ASSD 为体素网格单位。EMCAD兼容口径需单独运行并记录。Top-N和每轮测试仅供探索性记录。

复杂度：THOP 输入 [1,1,IMG_SIZE,IMG_SIZE]，保留原始计数不乘2；与 EMCAD 原 3 通道入口不能直接等同。PyTorch 原生统计参数；纯前向不包含数据读取、resize、文件写入。PROFILE_MODEL=0 禁用基准。

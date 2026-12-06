# 数据集适配
项目根目录上四级 data/Synapse，默认 train_npz、test_vol_h5、lists/lists_Synapse。支持 ROOT_PATH、VOLUME_PATH、LIST_DIR、OUTPUT_DIR 覆盖。
严格检验 train.txt / test_vol.txt 的18/12唯一患者、无重叠，不生成额外验证集，不修改公共数据。真实文件需在服务器验证。NPZ切片/完整H5均以with关闭。类别 0背景，1 Aorta，2 GB，3 KL，4 KR，5 Liver，6 PC，7 SP，8 SM；最终仍需数据源标签表确认。图像三次插值，标签及预测最近邻。按原尺寸拼接并计算三维指标。
PNG 使用 EMCAD 相同 overlay_masks 参数、排序颜色字典及透明度。无损 NPZ 原尺寸体数据，不伪造 NIfTI 的 spacing/origin/direction。真实颜色像素级一致性需服务器验证。概率图保存在网络输入网格，明确命名。

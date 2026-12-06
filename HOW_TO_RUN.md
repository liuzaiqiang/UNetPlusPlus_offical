# 启动方式（未验收）
在指定 codex1 分支的项目根目录：
```bash
git switch codex1
git pull --ff-only origin codex1
bash sh/install_unetplusplus.sh
CUDA_DEVICE=0 BATCH_SIZE=2 bash sh/smoke_test_synapse.sh synthetic
CUDA_DEVICE=0 BATCH_SIZE=2 bash sh/smoke_test_synapse.sh real
# 使用上一步生成的 smoke.pth 走真实测试入口；仅一个病例。
CUDA_DEVICE=0 CHECKPOINT=/实际路径/smoke.pth bash sh/start_test_synapse.sh
```
仅在真实验收完成后使用以下命令。默认每轮监测12测试病例Dice并按需完整评估，属于探索性模型选择，不是无偏测试。
```bash
CUDA_DEVICE=0 SEED=2222 MAX_EPOCHS=300 BATCH_SIZE=2 bash sh/start_train_synapse.sh
CUDA_DEVICE=0 MAX_EPOCHS=300 BATCH_SIZE=2 bash sh/run_seed_queue.sh synapse 2222 2222 3407
CUDA_DEVICE=0 CHECKPOINT=/实际路径/权重.pth bash sh/start_test_synapse.sh
# 不使用测试集挑权重的固定末轮方案
MONITOR_TEST=0 SYNAPSE_TOPK_ENABLED=0 SAVE_LAST=1 bash sh/start_train_synapse.sh
```
可覆盖 CONDA_BASE、CONDA_ENV_PREFIX、ROOT_PATH、VOLUME_PATH、LIST_DIR、NUM_WORKERS、IMG_SIZE、BASE_LR、BASE_FEATURES、SAVE_PNG、SAVE_PROBABILITY。
未实现断点续训入口、其他数据集适配和论文拼图工具；不提供虚假可执行命令。

冒烟脚本均后台启动，请查看返回日志是否出现 PASS，再执行下一步。PROFILE_MODEL=0 可显式关闭 THOP 和独立前向基准，原生参数量仍统计。安装脚本前台执行，方便发现依赖错误。

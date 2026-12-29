# 队列与复算入口

从仓库根执行。项目以不可变设计、相同任务键和原子落盘恢复，已完成任务由 logs/ok 下的收据跳过。验收和校准的单项入口如下。

```bash
export NCPU=112 CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3 -B -m pomo_lehd_interpretability.gpf8 status
bash pomo_lehd_interpretability/gpf8/launch.sh preflight
bash pomo_lehd_interpretability/gpf8/launch.sh pilot
bash pomo_lehd_interpretability/gpf8/launch.sh develop
bash pomo_lehd_interpretability/gpf8/launch.sh pairdev
bash pomo_lehd_interpretability/gpf8/launch.sh expand
```

本轮正式源码哈希与过往锁见设计锁及 changes。可直接运行 /usr/bin/python3 -B -m pomo_lehd_interpretability.gpf8.report 复查已封存的本机报告。

本次首先运行 initial，合并 pilot 与 develop 的基础部分。正式冻结、完整运行、崩溃恢复和复算使用以下入口。冻结只针对尚未生成正式批次的设计。run 与 resume 使用相同任务列表，一次只需要其中一个。运行时受原有时限和锁约束。

```bash
/usr/bin/python3 -B -m pomo_lehd_interpretability.gpf8 lock
bash pomo_lehd_interpretability/gpf8/launch.sh run
bash pomo_lehd_interpretability/gpf8/launch.sh resume
bash pomo_lehd_interpretability/gpf8/launch.sh verify
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/recompute.py confirm replica
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/casebook/replay.py
```

无需模型的独立复算可在原定墙钟到期后执行。工作区没有完整 run 目录时，先解压 minimal.zip，在解压出的 minimal 目录内执行独立脚本。报告及归档根据实际运行数据生成，不需要重做实验。封存后的结果版本按 SHA256SUMS 验证。

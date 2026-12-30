# GP Functional V9 复算与续跑

[中文研究报告](研究报告.md) · [HTML 版](研究报告.html) · [研究协议](PROTOCOL.md) · [V7 恢复与同族互补性](audit/v7_recovery.md) · [主判定](tables/decisions.csv) · [执行审计](audit/ledger.json)

## 从发布分支独立复算

在本分支的干净检出目录中，从仓库根执行以下命令。独立复算只需 CPU 和 Python 科学计算库。验证环境为 Python 3.10.12、NumPy 2.2.6、pandas 2.3.3 和 SciPy 1.15.3。

```bash
v9=analysis_outputs/gp_functional_v9
sha256sum --quiet -c "$v9/SHA256SUMS"
tar -xJf "$v9/offline.tar.xz"
sha256sum --quiet -c "$v9/offline.sha256"
python3 -B -m pomo_lehd_interpretability.gpf9.recompute
```

[离线包](offline.tar.xz) 含 360 个原始成本块及其元数据、巡回、面板、冒烟测试参照、重抽与置换计划。复算程序从开发、确认和复验的 2,816 个整数成本矩阵出发，分别核对 POMO 和 LEHD 的逐图结果、联合区间及置换结果。复算会刷新 [复算表](audit/recomputed.csv) 和 [误差记录](audit/recompute.json)。

[逐请求测时表](tables/time_requests.csv.gz) 可直接读取。若要核对 1,640 组在线测时原件和对应巡回，可另行执行以下命令。解压两个包共需约 1.1 GiB 空间。

```bash
v9=analysis_outputs/gp_functional_v9
tar -xJf "$v9/timing.tar.xz"
sha256sum --quiet -c "$v9/timing.sha256"
```

[发布清单](SHA256SUMS) 校验分支内 V9 源码、报告、表格和压缩包。[离线清单](offline.sha256) 与 [测时清单](timing.sha256) 沿用本机原始文件的 SHA-256。两个包都以仓库根为解压起点。原始权重、历史研究缓存、运行收据和控制台日志保留在本机。[阶段时间线](logs/events.jsonl) 记录了运行过程。

## 在原实验环境中续跑

下列全流程命令和测试还依赖本机的历史模块（包括 `kul_v3`）、V7 原档、官方权重和 GPU 环境。上面的独立复算无需这些依赖。

在项目根目录使用本机 /usr/bin/python3，固定原始 POMO 3100、LEHD 150。需要 NumPy、pandas、SciPy、pyarrow、PyTorch、Numba、scikit-learn、Matplotlib、pytest，原始提取器需要 Rscript、salesperson 1.0.0 和 data.table。实际版本见 environment.json。当前机器为 V8 保留物理卡 1，V9 只使用卡 0。命令均在仓库根运行。

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3 -B -m pomo_lehd_interpretability.gpf9.run --stage audit
nice -n 12 /usr/bin/python3 -B -u -m pomo_lehd_interpretability.gpf9.run --stage all --resume
/usr/bin/python3 -B -m pomo_lehd_interpretability.gpf9.monitor
/usr/bin/python3 -B -m pomo_lehd_interpretability.gpf9.recompute
/usr/bin/python3 -B -m pytest -q -p no:cacheprovider --basetemp=analysis_outputs/gp_functional_v9/cache/test-temporary pomo_lehd_interpretability/gpf9/tests
```

原文为 cd0d22a 的 docs/experiments/GP_FUNCTIONAL_V9.md，逐字副本在 PROTOCOL.md。主分支存在分叉，git pull --ff-only 已取回远端，未改动本地分支。历史原始缓存大于 Git 发布内容。每个阶段收据在 logs，整块 NPZ 和同名 JSON 均通过校验才会复用。在线记录按阶段、模型、批量、轮次和配置落盘。中断后使用相同的 all --resume 命令，可直接复用完整区块。阶段顺序为 audit、panels、dev、freeze、test、analyze、timing、report。推理和测时需要宿主机 GPU 权限。独立复算只需 Python 科学计算栈和 V9 数据，采用排序间距及生存概率重建 11 组期望、读出、联合带和置换结果。

- 旧档按阶段与 i 联结。v7_pairs 和 v7_by_family 保留一次实际抽样及固定零号起点后的积分结果。
- 新图以 root 为主键，k 为 P 或 L，b 为族内生成区块序号，j 为块内图号。panels/roots.csv 保留五类种子、生成参数和身份。manifest.csv 每图每模型一行。成本块的第一维按 j 排列，其后为方向与起点，t 最后一维是访问次序，C 为原图整数闭环成本。
- paired.csv.gz 的 A、B 和混合长度以百万分之一坐标单位计。a 和 b_cost 使用共同分母 S。D 为 b_cost 减 a，正值有利多起点。cost_ 列均为同分母相对成本，GP_length 是在线决策对应的期望原始长度。方向、起点抽样的 256 对复测只用于稳定性。
- tables/family.csv、overall.csv 中 _lo、_hi 是同步分层整块重抽的普通区间。_sim_lo、_sim_hi 是 34 项联合带推出的主判定界。comparisons 中正 gain 表示 GP 节省成本。空值表示无分母、恒定或无法定界。prediction 的 AA、AB、BA、BB 首字母为真实方向，次字母为预测方向。
- 时钟采用单图及固定 8 图请求。结果计入求解前、按选择分桶、主机与设备同步、解码及完整计价。每轮轮换配置顺序。在线调用与预存特征的记录分开。完整面板的期望用于质量比较。

## 审计补充

主流程结束后可独立重放在线与离线候选的首次动作分歧。该步骤使用同样的冻结权重，单独加载 GPU，不能与计时进程同时运行。复算科学结论本身不需要这项补充。下列命令还会刷新报告、重跑验收和核验校验和。HTML 报告依赖 Python Markdown。核验清单以仓库根目录为基准，跳过运行锁、可变调度日志和内部缓存。

```bash
CUDA_VISIBLE_DEVICES=0 nice -n 12 /usr/bin/python3 -B -u -m pomo_lehd_interpretability.gpf9.precision
nice -n 12 /usr/bin/python3 -B -u -m pomo_lehd_interpretability.gpf9.run --stage report
sha256sum --quiet -c analysis_outputs/gp_functional_v9/SHA256SUMS
```

报告文件为 [研究报告.md](研究报告.md) 和 [研究报告.html](研究报告.html)，HTML 在本地使用相对路径加载图片和表。主分析设计与代码版本在 design_lock.json，方程在 fit_lock.json，时间预算在 time_lock.json，报告和补充审计代码版本在 audit/ledger.json。未发布数据需要本机 V7 原档和两个官方 checkpoint。正式数据包的 NPZ 包含全部巡回，按 np.load(..., allow_pickle=False) 读取。旧档表格的 b 字段仅表示生成块，模型内候选成本以 a、b_cost 表示。

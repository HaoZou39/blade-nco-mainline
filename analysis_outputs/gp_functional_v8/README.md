# GP Functional V8

研究问题是远端待访节点改变后，正确的偏好更新何时未能转化为正确动作。两个模型共用相同的物理输入、精确约束定义与整数成本。官方参数冻结。按后续授权仅发布核心代码、报告、表格、示例与主检验复算包。原始大表、完整路径、缓存、权重和其他本地工作留在本机。

- [研究报告](REPORT.md)、[交互对比](decision.html)、[摘要](BRIEF.md)、[数学与反证](MATH.md)、[协议](PROTOCOL.md)
- [24 张表](core.xlsx)、[CSV 索引](tables/index.csv)、[案例](casebook/index.csv)、[主检验数据包](minimal.zip)
- [设计锁](design_lock.json)、[确认锁](confirm_lock.json)、[复验锁](replication_lock.json)、[来源](run_manifest.json)
- [执行](status.json)、[证据](scientific_verdict.json)、[限制](limitations.md)、[覆盖](coverage.csv)、[遗留](remaining_tasks.csv)
- [独立脚本](recompute.py)、[命令](resume_commands.md)、[校验](SHA256SUMS)

## 在 GitHub 精选版中核验

本分支包含两批主检验所需的数据投影、全部核心表、66 个案例、8 个网格反转示例、分析代码和研究报告。此版本的 SHA256SUMS 覆盖分支内的 V8 文件。status.json 内的 sha256sum 指向本机完整归档清单。实际研究目录中的完整原始表和缓存不在分支内。

从仓库根使用已安装 NumPy、pandas、PyArrow 的 Python 3 环境执行以下命令。独立脚本无需 GPU、权重或本机历史代码。

~~~bash
cd analysis_outputs/gp_functional_v8
sha256sum --quiet -c SHA256SUMS
python3 -B casebook/replay.py
python3 -B casebook/grid_replay.py
python3 -m zipfile -e minimal.zip unpacked
cd unpacked/minimal
python3 -B recompute.py confirm replica
~~~

## 本机完整研究环境


命令从仓库根执行，默认本机 /usr/bin/python3，需 NumPy、SciPy、pandas、PyArrow、Numba、PyTorch、scikit-learn、R 以及已核验的两模型与 Concorde。完整重跑还依赖本机早期项目模块、历史面板、已安装的 Concorde 与官方冻结模型。远端精选版没有 V3–V6 本机全部模块，独立复算包和案例可单独运行。最小数据包可独立核对统计分析。公开检出后，先解压 minimal.zip，在生成的 minimal 目录使用 `python3 recompute.py confirm replica`。下方第一条用于本机完整工作区。研究代码保存在 [gpf8](../../pomo_lehd_interpretability/gpf8/)。

```bash
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/recompute.py confirm replica
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/casebook/replay.py
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/casebook/grid_replay.py
/usr/bin/python3 -B -m pomo_lehd_interpretability.gpf8 status
(cd analysis_outputs/gp_functional_v8 && sha256sum --quiet -c SHA256SUMS)
```

## 数据字典

每个批次位于 run 下。pilot、dev、cal 分别用于验收、开发和校准。confirm 和 replica 独立。ood 为四个未见结构族，novel 为两个新加探索族。输出中的 P 对应 POMO，L 对应 LEHD。C 为独立构造池。自然来源 P 和 L 与决策模型 k 分开。O、R、N 各代表最优正向、反向和几何最近邻。

| 内容 | 位置与复查键 |
|---|---|
| 母图 | inputs.npz 的 x 和 lab，meta.parquet 的 i、blockno、family、coord、canonical。构造图在 swap/{i}.json.gz，与自然图的 i 分属不同空间 |
| 状态与动作 | native_P.npz 和 native_L.npz 的 t、score。steps.parquet 的 i、k、j 指当前点在轨迹中的零基位置，P=t[:j+1]。lines/{i}.json.gz 保存所有最优集合、真值与见证 |
| 锚点与搜索 | anchors/{i}.json.gz 分模型记录 step、pi、B、trials、out。替换时用物理 slot 和 v 回填。sampling、anchors、search 三张 Parquet 表汇总采样和筛选 |
| 反转对 | pairs.parquet 与 paired/m*.json.gz 按 pid 对齐。C 开头为构造，N 为自然。side=0 表示 A，side=1 表示 B。pairs 中 j 表示竞争点，step 表示真实决策步 |
| 原生分数 | raw_L.parquet、raw_P.parquet 按 pid、side、view，legal 给出分数列的物理顺序。0 为恒等输入。原始矩阵与 FP32 输入舍入漂移在 drift.parquet 分开 |
| 动作费用 | quotes.parquet 按 pid、side、action 存完整 Q、整数 reg 和后缀见证。behavior.parquet 把两侧合并，rB 用 pp，regB 用原始整数 |
| 内部操作 | site、paths、dose、matching、edit、support 各模型分别存放。用 pid、k、side、arm 连接。ordinary 为匹配普通反转对照。recipients 的 eligible 和 trigger 只表示冻结算法触发 |
| 续解 | continuations.parquet 按 pid、k、side、action 去重。原前缀与 suffix 连接成闭环。savings.parquet 中 *_save 正号表示节省 |
| 资源集合 | resources、account、groups、cuts、grid 子目录按根保存。group_sets、fade、transitions、costs 用于核对各自账本，联合和静态成本不可加总 |
| 证书 | lines、bounds、posterior、checkroot、checkpair、audit.json，及各任务的 receipts。小图核验见 checks。缓存仅供加速，不属于唯一证据 |
| 统计 | contributions.parquet、bootstrap/main.csv、bootstrap/recalculated.csv、bootstrap/samples.npz 和分块、逐族、次级及诊断文件。H03/H04 主量已减去 0.10，A 非劣项已加 0.02 |

共享卷在启动之前已经低于 20% 可用。大规模可重建缓存位于 /dev/shm，工作盘保留 20% 以上。研究仓库仅保存压缩的可恢复记录、必要见证和报告，实行 900 GiB 可用量保护。系统断电后可从已落盘的任务分片重建临时缓存。

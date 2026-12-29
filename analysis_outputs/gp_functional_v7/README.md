# GP Functional V7 · 动态结构职责与节点未来价值

在同一张 TSP 图上交换一个远端待访节点，局部最近邻可能从唯一最优动作变成必须保留的端点。冻结 LEHD 在确认批的严格端点反转中有 83.28% 的偏好更新方向正确，33.28% 的状态对两侧都选对。POMO 分别为 56.88% 和 0.625%。这些比率描述构造的 C1 挑战，不能当作自然轨迹中的发生率。

[研究摘要](研究摘要.md) · [完整报告](研究报告.md) · [30 个科学问题](docs/科学问题.md) · [数学证明](docs/数学证明.md) · [24 张结果表](tables/index.csv) · [Excel 工作簿](GP_FUNCTIONAL_V7.xlsx) · [V7 源码](../../pomo_lehd_interpretability/gpf7/)

下载后在本地打开 [HTML 报告](研究报告.html) 或 [交互回放](casebook/index.html)。各案例的输入、完整前缀、精确真值和模型选择见 [案例索引](casebook/index.csv)。

## 从本分支复核

从仓库根目录执行。主检验复算使用 NumPy 和 pandas，33 个案例回放只用 Python 标准库。联合价格反例需要 NumPy 和 Numba，小图验收需要 NumPy 和支持 milp 的 SciPy。以下步骤不需要模型权重或 GPU。

```bash
python3 -B analysis_outputs/gp_functional_v7/recompute.py
python3 -B analysis_outputs/gp_functional_v7/casebook/replay_cases.py
python3 -B analysis_outputs/gp_functional_v7/casebook/joint_replay.py
python3 -B -m pomo_lehd_interpretability.gpf7.accept
sha256sum -c --quiet analysis_outputs/gp_functional_v7/SHA256SUMS
```

主检验按母图和生成区块配对，每批进行 10,000 次区块重采样并分别做 Holm 校正。复算应与 [独立记录](independent_replay/portable.txt) 中的 16 个估计、区间和校正值相符。联合短边反例来自复验母图 362，三条单独禁用价格为零的边联合禁用时产生 9,706 的整数代价。

| 资料 | 范围 |
|---|---|
| [确认](run/confirm/primary.csv) 和 [复验](run/replica/primary.csv) | 2,400 与 1,200 个自然母图。H1、H2、H3、H4、H7 两批均通过，H5、H6、H8 未确立 |
| [分布外](run/ood/primary.csv) | 四种未见结构共 768 个自然母图，只作探索。H1 缺有效供体，H3 缺充分共同支持 |
| [科学结论](scientific_conclusions.json) 和 [次级分析](secondary_hypotheses.csv) | 原生计算路径有功能作用，具体职责语义的选择性利用仍未确立 |
| [设计记录](design_public.json)、[确认锁](confirm_lock.json)、[复验锁](replication_lock.json) | 设计公开副本使用仓库相对路径。正式锁中的 design_sha 对应原始本地设计文件 |
| [补充范围](supplement_scope.json) | C2、C3、C4 与联合几何移动在主检验后单列，不改变主样本 |
| [结果状态](execution_status.json) 和 [独立核验](independent_replay/) | 状态和原始文件哈希指向完整研究归档。本分支所含文件使用 SHA256SUMS 校验 |

## 数据和复现边界

确认与复验的 `run/<phase>/*.csv.gz` 保存复算所需的合成数据列。自然状态按母图 i、模型 k 和位置 j 标识。挑战按母图 i、类别 kind、几何 variant、状态侧 side 和模型 k 配对，母图编号与自然面板分开。步骤表只保留 H3 用到的 LEHD 状态，动作与干预表只保留 H4 至 H8 用到的条件。其余统计表保留相应的完整分析分母。

[导出脚本](export_replay.py) 可从原 V7 归档或解压后的主统计数据包重建这些列，需额外安装 pyarrow。[复算脚本](recompute.py) 对 CSV 和原始 Parquet 使用相同的统计公式。案例回放核验已记录动作与精确最优成本的关系。

本分支保留 V7 研究实现。原始队列依赖历史研究模块、冻结 checkpoint、Concorde、R 特征提取和本地面板，仍受原实验时限约束。完整训练与推理环境、第三方权重、历史封存数据、运行缓存和大体积原始归档未随本分支分发。启动脚本采用相对路径。源码中的历史文件引用用于追溯原实验。

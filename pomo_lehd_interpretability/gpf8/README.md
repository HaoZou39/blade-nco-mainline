# GP Functional V8

本目录为冻结求解器的研究源码。[报告、复算包、案例和表格](../../analysis_outputs/gp_functional_v8/README.md) 在独立结果目录。最小复算包可移植运行。

本机完整队列另依赖项目既有的 V3–V6 模块、官方模型、精确求解器与未公开的原始历史输入。运行时限和三份正式锁属于本次实验记录。各模块功能如下。

- 由 __main__.py、schedule.py、formal.py 与 launch.sh 管理队列和锁。
- 使用 accept.py、preflight.py、tests.py、exact.py、oracle.py 与 verification.py 认证优化真值。
- 使用 anchors.py、paired.py、bounds.py 和 axes.py 构造物理状态与几何对照。
- 使用 engine.py、probes.py、edit.py、continuations.py 测量表示与消息作用。
- 使用 primary.py 与 independent.py 分别计算、独立复核主检验。
- 使用 report.py、book.py、casebook.py、archive.py 制作交付和验收记录。

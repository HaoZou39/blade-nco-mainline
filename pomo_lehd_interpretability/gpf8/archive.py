"""Result packaging and checksums; does not generate data, fit thresholds, or change lock decisions."""
from .base import *
from zipfile import ZipFile,ZIP_DEFLATED
import re
def package(phases=('confirm','replica'),folder='minimal'):
    base=Z/folder
    write(base/'recompute.py',(SRC/'independent.py').read_bytes())
    for obj in ['design_lock.json','design_lock.sha256','confirm_lock.json','confirm_lock.sha256','replication_lock.json','replication_lock.sha256','PROTOCOL.md']:
        write(base/obj,(Z/obj).read_bytes())
    for tag in phases:
        source=R/tag;dst=base/'run'/tag
        def copy0(file,cols=None,cond=None):
            q=tab(source/file,columns=cols)
            if cond is not None:q=cond(q)
            table(dst/file,q)
        copy0('roots.parquet',['i','k','opt','block','family','gap'])
        copy0('steps.parquet',['i','j','k','B5','r','opt','a'],lambda q:q[q.B5])
        copy0('pairs.parquet',['pid','src','kind','primary','i','n','j','block','tier','step','opt','family'])
        copy0('quotes.parquet',['pid','side','action','reg'])
        if (source/'swap_index.csv').exists():write(dst/'swap_index.csv',(source/'swap_index.csv').read_bytes())
        write(dst/'bootstrap/main.csv',(source/'bootstrap/main.csv').read_bytes())
        copy0('compare.parquet',['pid','ctrl','src','k','kind','style'])
        copy0('continuations.parquet',['pid','side','k','action','suffix','full'],lambda q:q[(q.side==1)&q.pid.str.startswith('N')])
        a=tab(source/'pairs.parquet')
        eligible=a[(a.primary)&(a.kind=='E1')&(a.tier=='C1')]
        npz(dst/'inputs.npz',x=inputs(tag)['x'])
        for k in 'LP':
            ids=set(eligible[eligible.src.isin(['C',k])].pid)
            copy0(f'raw_{k}.parquet',['pid','side','view','legal','raw','prob','action'],lambda q:q[q.pid.isin(ids)&q.view.isin(list('01234567'))])
            copy0(f'edit_{k}.parquet',['pid','arm','side','action'],lambda q:q[q.arm.isin(['noop','amplify','ordinary','e0_l0','m1_e0_l0'])])
            save(dst/f'matching_{k}.json.gz',[dict(pid=r['pid'],donor=r['donor']) for r in read(source/f'matching_{k}.json.gz')])
            npz(dst/f'native_{k}.npz',t=load(source/f'native_{k}.npz')['t'])
    write(base/'README.md','''# V8 主检验最小数据包

从此包所在目录执行 `/usr/bin/python3 -B recompute.py confirm replica`，仅需 NumPy 与 pandas 的 Parquet 支持。程序按实际动作、合法物理 ID、原始分差、整数报价与分支续解重新计算每一主量、置信区间和 Holm 检验，并与两批参考值逐项比对。这里保存原始表的必要投影，steps 表只保留全部 B5，候选评分只保留主样本。附设计哈希。该包不包含权重和本机求解器，不能替代完整的最优性重新求解与消息干预原始记录。
''')
    q=subprocess.run([sys.executable,'-B',str(base/'recompute.py'),*phases],capture_output=True,text=True)
    write(base/'check.txt',q.stdout+q.stderr);assert not q.returncode,q.stderr[-1500:]
    write(base/'SHA256SUMS',''.join(f'{digest(p)}  {p.relative_to(base)}\n' for p in sorted(base.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
    out=base.with_suffix('.zip');t=temp(out)
    with ZipFile(t,'w',ZIP_DEFLATED,compresslevel=3) as archive:
        for p in sorted(base.rglob('*')):
            if p.is_file():archive.write(p,p.relative_to(base.parent))
    with ZipFile(t) as archive:assert not archive.testzip()
    t.replace(out)
def docs():
    write('recompute.py',(SRC/'independent.py').read_bytes())
    write('README.md','''# GP Functional V8

研究问题是远端待访节点改变后，正确的偏好更新何时未能转化为正确动作。两个模型共用相同的物理输入、精确约束定义与整数成本。官方参数冻结。按后续授权仅发布核心代码、报告、表格、示例与主检验复算包。原始大表、完整路径、缓存、权重和其他本地工作留在本机。

- [研究报告](REPORT.md)、[交互对比](decision.html)、[摘要](BRIEF.md)、[数学与反证](MATH.md)、[协议](PROTOCOL.md)
- [24 张表](core.xlsx)、[CSV 索引](tables/index.csv)、[案例](casebook/index.csv)、[主检验数据包](minimal.zip)
- [设计锁](design_lock.json)、[确认锁](confirm_lock.json)、[复验锁](replication_lock.json)、[来源](run_manifest.json)
- [执行](status.json)、[证据](scientific_verdict.json)、[限制](limitations.md)、[覆盖](coverage.csv)、[遗留](remaining_tasks.csv)
- [独立脚本](recompute.py)、[命令](resume_commands.md)、[校验](SHA256SUMS)

## 使用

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
''')
    write('resume_commands.md','''# 队列与复算入口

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
''')
def manifest():
    # Exclude volatile, re-creatable files, systemd locks and the manifest itself.
    def files():
        for path in sorted(Z.rglob('*')):
            rel=path.relative_to(Z)
            if rel.parts[0]=='cache' or rel.name.startswith('.') or rel.parts[:2]==('checks','booktest') or rel.name=='queue.lck' or path.is_symlink() or rel.as_posix() in ('SHA256SUMS','status.json','logs/report.log','logs/report.plan.json','logs/ok/report.json'):continue
            if path.is_file():yield path
    write('SHA256SUMS',''.join(f'{digest(p)}  {p.relative_to(Z)}\n' for p in files()))
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=Z,check=True)
if __name__=='__main__':docs();package();manifest()

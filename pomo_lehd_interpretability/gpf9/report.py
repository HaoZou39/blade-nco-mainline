"""Published tables, figures, Chinese manuscript and integrity index."""
import html
from .base import *
from . import figures,supplement
from .figures import PH,FN

def val(x,n=3):
    return f'{x:.{n}f}' if pd.notna(x) else '不可估'

def band(a,m,n=3,sim=False):
    key=m+('_sim' if sim else '')
    l,h=a[key+'_lo'],a[key+'_hi']
    return f'{val(a[m],n)} [{val(l,n)}, {val(h,n)}]' if pd.notna(l) else f'{val(a[m],n)} [无法定界]'

def grid(columns,rows):
    def line(v):
        return '| '+' | '.join(map(str,v))+' |'
    return '\n'.join([line(columns),line(['---']*len(columns)),*(line(v) for v in rows)])

def selected(path):
    t=tab('tables/'+path+'.csv')
    return t[t.phase.isin(TEST)].copy()

def family_summary():
    data=selected('family')
    raw=selected('zero_fit')
    pred=selected('prediction')
    result=[]
    for k in 'PL':
        rows=[]
        for t in data[data.k==k].itertuples():
            w=raw[(raw.phase==t.phase)&(raw.k==k)&(raw.family==t.family)].set_index('formula')
            g=pred[(pred.phase==t.phase)&(pred.k==k)&(pred.family==t.family)&(pred.method=='GP')].iloc[0]
            direct=val(w.loc['GP_'+k,'rho_D'])
            if k=='P':
                direct+=' / '+val(w.loc['GP_P100','rho_D'])
            rows.append([PH[t.phase],FN[t.family],val(t.D),val(t.A_win*100,1),val(t.B_win*100,1),val(t.tie*100,1),
                         val(t.W,6),direct,val(g.rho),val(g.R)])
        result.append('### '+LABELS[k]+'\n\n'+grid(['批次','生成族','平均 D','A 胜 %','B 胜 %','平 %','W','原 GP ρ','校准 ρ','块内 R'],rows))
    return '\n\n'.join(result)

def timing_text():
    t=selected('time_curves')
    cfg=read('time_lock.json')['rules']
    audit=read('audit/time_validation.json')
    def at(phase,k,b,m):
        return t[(t.phase==phase)&(t.k==k)&(t.batch==b)&(t.method==m)].iloc[0]
    costs=[];matches=[];headline=[]
    for k in 'PL':
        fixed={'P':'B','L':'A'}[k]
        ms=' / '.join(val(at(p,k,1,'GP_online').mean_ms,2) for p in TEST)
        ref=' / '.join(val(at(p,k,1,fixed).mean_ms,2) for p in TEST)
        headline.append(f'{LABELS[k]} {ms} ms，固定 {fixed} 为 {ref} ms')
        for b in (1,8):
            rule=cfg[k][str(b)]
            for phase in TEST:
                z=at(phase,k,b,'GP_online')
                c=at(phase,k,b,'GP_cached')
                s=at(phase,k,b,fixed)
                costs.append([LABELS[k],PH[phase],b,val(s.mean_ms),val(c.mean_ms),val(z.mean_ms),
                              val(z.median_ms_request),val(z.p90_ms_request),val(z.graphs_s,1),
                              val(z.choice_ms),val(z.peak_MB,1)])
                for method in (rule['best'],'matched' if rule['match'] else None):
                    if method is None:
                        continue
                    a=at(phase,k,b,method)
                    if method=='matched':
                        mix=rule['match']
                        label=f"{mix['left']} 与 {mix['right']}，后者 {mix['p_right']:.2%}"
                    else:
                        label=method
                    matches.append([LABELS[k],PH[phase],b,label,val(a.mean_ms),val(a.time_delta_pct,2)+'%',
                                  '是' if a.within_5pct else '否',band(a,'gain',5)])
    top='两模型的 GP 都没有带来路径节省，计入在线特征和推理后不推荐作为逐图切换应用，单图平均用时为 '+ '，'.join(headline)+'。[计时表](tables/time_curves.csv)'
    costtab=grid(['模型','批次','批量','固定','预存 GP','在线 GP','请求中位','请求 P90','图/秒','提取与选择','峰值 MB'],costs)
    comptab=grid(['模型','批次','批量','静态对照','ms/图','与在线差','等时','对照减 GP [95%]'],matches)
    text=f"""## 6　相同时间下的实际成本

在同一张 RTX 4090 上轮换配置，先用 smoke 对每个配置预热 5 轮，再同步计时 10 轮。开发集每块第一根共 48 张，两个留出批次各 64 张。每批量独立校准。在计时入口只读原图、锁定计划和相应的输入特征，先定策略，再执行其全部候选。预存口径只免去特征提取，两种口径都计算 GP 和读出。计时包含 CPU 分桶、传输、等待、解码、闭环择优和还原次序。相同视图共享编码。峰值为该计时进程已分配 GPU 内存，包含已预热的图缓存，逐方法估算另列。

固定列用 POMO 的 B 与 LEHD 的 A。均时和选择耗时是每图毫秒，中位数和 P90 是每请求毫秒。图/秒按总吞吐计算。

{costtab}

先按开发集平均总时间选出不超预算的最低成本固定配置，再从静态时间与成本下凸包的相邻配置独立于图特征混用。[预算锁](time_lock.json) 给出固定概率。每个请求按该概率选一个配置，按轮次做随机化取整。质量按整批 512 张图和锁定概率算期望。时间以实测为准，差值为对照除以 GP 再减 1。只有差幅在 5% 以内可以近似等时比较。表中正收益代表 GP 更好。

{comptab}

[全部 11 个静态网格点及在线配置](tables/time_curves.csv) · [逐请求计时](tables/time_requests.csv.gz) · [锁定预算对照](tables/time_controls.csv)

![实际耗时与质量](figures/time.png)

逐请求核验了 {audit['clocked_requests']:,} 次调用、{audit['checked']:,} 条在线巡回。物理起点、方向、合法性、分支、闭环计价及返回最短值均通过。与离线批量 128 的记录相比，{audit['path_differences']:,} 条访问序列不同，{audit['cost_differences']:,} 条成本不同，最大整数绝对差 {audit['max_abs_delta']:,}。这里按实际执行次数计，包含同样计划的多轮重放。详见[分歧定位](audit/timing_differences.csv)。质量仍取锁定的完整离线期望，不用在线样本改写矩阵。"""
    text+=f"""

其中有 {audit['best_differences']:,} 个逐图返回最短值与同一计划在离线矩阵中的值不同，在线 GP 对应 {audit['gp_best_differences']:,} 个。计时数据的配对质量比较统一使用 800 格期望。对照时间超出容差的行只用于描述。

**按模型解读。** POMO 确认批的 8×4 固定配置单图为 6.65 ms，低于 GP 的 8.28 ms，期望路径还短 0.515%。复验为 6.46 对 7.53 ms，短 0.557%。POMO 预算混用对照只有复验单图进入等时容差，未在两批共同实现等时。LEHD 单图的固定 A 在两批都与 GP 等质量且更快。把部分请求从 8 个起点增加到 16 个，实测用时与 GP 的差异均小于 0.6%。单图请求的期望成本在两批分别少 0.0400% 和 0.0404%，八图批量下分别少 0.0215% 和 0.0217%。"""
    if (OUT/'audit/precision.json').is_file():
        pr=read('audit/precision.json')
        if pr['total']:
            text+=f"""

**浮点复核。** 合并重复轮次后有 {pr['unique_cells']} 个不同的母图、模型、视图、起点组合出现轨迹分歧。在每条分歧的首个不同动作之前固定相同合法前缀，分别按原来两种 FP32 批量形状重放。{pr['unique_shapes']} 个按配置和批量分列的记录中，{pr['reproduced']} 个复现了两边的动作。两动作到当步最高分的最大距离为 {pr['max_two_action_distance']:.3g}，中位数为 {pr['median_two_action_distance']:.3g}。这项事后数值核验不参与任何选择或模型拟合。[首分歧分数](audit/precision.csv)"""
    return top,text

def compose(timing):
    overall=selected('overall')
    p=selected('prediction_equal')
    random=selected('randomness')
    stable=selected('stability_equal')
    fit=read('fit_lock.json')['fit']
    proof=read('audit/recompute.json')
    stamped=read('audit/history.json')
    if timing:
        fourth,section=timing_text()
    else:
        fourth='两模型分别兑现 0% 和 0% 的选择收益，在线测时仍在运行，等时结论待核验。'
        section='## 6　运行成本\n\n两模型在线测时尚未完成。'
    compare=[];support=[];sensitivity=[];main=[];methods=[]
    for k in 'PL':
        for phase in TEST:
            t=overall[(overall.phase==phase)&(overall.k==k)].iloc[0]
            z=random[(random.phase==phase)&(random.k==k)&(random.family=='equal')].iloc[0]
            a=stable[(stable.phase==phase)&(stable.k==k)].iloc[0]
            y=p[(p.phase==phase)&(p.k==k)&(p.method=='GP')].iloc[0]
            common=[LABELS[k],PH[phase]]
            compare.append([*common,val(z.D_hist_W,4),val(z.D_hist_int_W,4),val(z.draw_W,4),
                            val(a.draw_extra,4),val(100*a['agreement_0.05'],1)+'%',val(t.W,6)])
            support.append([*common,val(t.MAE,4),val(100*t.relative_MSE_gain,1)+'%',int(t.constant_blocks),
                           '/'.join(str(int(y[c])) for c in ['AA','AB','BA','BB']),val(y.balanced_accuracy)])
            sensitivity.append([*common,val(t.global_to_family,5),val(t.block_W,6),val(t.trim_W,6),val(t.regret,6)])
            main.append([*common,band(t,'W',6),band(t,'R',3,True),band(t,'U',4,True),val(t.select_A*100,0)+'%'])
            methods.append([*common,*[val(t['vs_'+m],5) for m in ['A','B','dev_static','mix24','mix42','geometry','active','active_GP','shuffled']]])
    text=f"""# 换起点还是换视图？冻结 POMO 与 LEHD 的逐图配对验证

**GP Functional V9 · TSP100 · 确认 / 独立复验 · 每批 512 张图、64 个区块**

1. V7 两个模型共享 528 张原图，确认 192、复验 144、域外 192，共 1,056 个图与模型配对，整数成本差异 0 项。[恢复核对](audit/v7_recheck.csv)
2. 同一生成族内，POMO 两批逐图可选空间 W 均为 0%，LEHD 为 0.000354% / 0.001506%，点估计都低于 0.02% 实用界。[分族表](tables/family.csv)
3. 冻结公式经开发集线性校准后，POMO 的块内 R 为 0.306 / 0.394，LEHD 为 0.235 / 0.207，两者排序均复现，但 POMO 在所有留出图选 B、LEHD 全选 A，实际收益 U 均为 0%。[预测表](tables/prediction_equal.csv) · [主判定](tables/decisions.csv)
4. {fourth}

这里 A 指同一朝向取 8 个物理起点，B 指同一物理起点遍历 D4 八视图。两者各返回最短合法巡回。D 大于零有利 A。除注明的最优 Gap 以外，数值单位是相对该图两种期望成本均值 S 的百分比。每张图先积分，再对同族图等权，最后对四族等权。

## 1　同一生成族里有多少反向获胜的图

每行 128 张母图、16 个完整区块。胜负按 ±0.05% 判定，接近平局图全部保留。原 GP 的 ρ 是不拟合的族内 Spearman，POMO 顺序为 GP_P 与 GP_P100。校准 ρ 与块内 R 来自独立的开发集读出。恒定预测的块按协议给 R 贡献零。

{family_summary()}

POMO 在 1,024 张留出图上全部满足 D<0，最接近平局的一张为 −0.000892%。LEHD 确认有 1 张 D<0，复验有 6 张，超过 0.05% 的 B 优势分别有 1 和 4 张，均为聚类图。其余两张混合图位于平局带。分差完整分位数、平均赢幅、原始与标准化长度、P、N 和区间见[族内数值](tables/family.csv)，0 与 0.10 阈值另见[敏感性表](tables/sensitivity.csv)。

![同尺度分布](figures/distribution.png)

[分模型累积分布](figures/cdf.png) 保留两批的全部极端图。

## 2　历史单次配对为何看起来更有空间

本机完整 CSV、各 108 行巡回、身份、原始坐标、F85 和最优值档案都保留了。表 23 和三阶段汇总中，各项未舍入平均 Gap 的最大差为 1.78×10⁻¹⁵ 个百分点。原方向的起点 0 与八方向中的第一条在 1,056 对上连访问次序也一致，故只有 107 种不同组合。旧档从巡回重新计价，未重启旧任务。精简表仅用于交叉核对，域外使用本机完整表。

| V7 阶段 | 每模型图数 | POMO 单次 W → 固定 0 后积分 | LEHD 单次 W → 固定 0 后积分 |
|---|---|---|---|
| 确认 | 192 | 0.1427 → 0.1206 | 0.0935 → 0.0703 |
| 复验 | 144 | 0.1666 → 0.1544 | 0.0934 → 0.0669 |
| 域外 | 192 | 0.1795 → 0.1625 | 0.0822 → 0.0443 |

这里积分只覆盖从其余 99 个起点抽 7 个的随机性。B 的物理起点与 A 的朝向仍固定。[旧档分族与原 GP](audit/v7_by_family.csv) · [旧档逐图值](audit/v7_pairs.csv) · [按真实单向百起点平均 Gap 分层](audit/v7_opt_strata.csv)

在同一批 V9 图上可以隔离口径变化。前两列模仿历史，第三列允许事后挑中某次部署里更短的一个解，第四列是它超出可部署逐图期望空间的部分。每图 256 对独立部署，每次 A、B 共用锚点，按赢、平、负三类计算重复一致率。重抽并未增加样本量。

{grid(['模型','批次','历史单次','固定 0 积分','随机单次事后','多算的空间','重复一致','期望 W'],compare)}

随机抽取的胜负很不稳定。以 POMO 复验为例，单次事后空间 0.1845%，但在看到路径之前，逐图无一例期望成本优于固定 B。LEHD 的少量反例也无法支撑实用量级的收益。[口径对照及配对区间](tables/randomness.csv) · [固定朝向、固定起点及共享锚点重复](tables/stability.csv)

## 3　排序、校准与切换

使用 V7 冻结的完整 AST、原标准化、带符号的保护除法、裁剪和目标反变换。历史三个阶段共 4,368 张图的旧列逐项吻合。GP_P 与 GP_P100 都以相对最优的 Gap 为目标，原训练根数 2,600 和 960，验证根数 1,000 和 384。二者的差值是不同训练子集下的描述性量，不能直接解释为八起点对八视图的优势。差值与单轨迹到同方向百起点改善的四族平均 ρ 为 0.367 / 0.356，与 D 则为 −0.293 / −0.351。LEHD 的 GP_L100 恒为 −0.0000119867，只作负对照。[逐族原公式与 A、B 改善](tables/zero_fit.csv) · [原值漂移](tables/gp_output.csv)

只在 dev9 的 384 张图上分别拟合一次 Ridge，斜率惩罚为 1，截距不惩罚。每个输入列用开发均值与总体标准差变换，精确常数移除。预测正选 A，负选 B，零用开发集最佳固定。原量纲读出可手算如下。

- POMO 的预测 D = {fit['P']['models']['GP']['equation']}
- LEHD 的预测 D = {fit['L']['models']['GP']['equation']}

{grid(['模型','批次','MAE','相对族均值的 MSE 改善','恒定块 /64','AA/AB/BA/BB','平衡准确率'],support)}

混淆矩阵首字母是真实方向，次字母为选择。POMO 的平局带外缺少 A 类，平衡准确率无定义。LEHD 的 GP_L 存在大量相同输出，均匀族两批均恒定。正的 R 可以来自对同一优势方向的幅度排序。POMO 两批预测上界仍分别只有 −0.123、−0.122，LEHD 两批预测下界均约 0.123，均未跨过零。

![留出校准](figures/calibration.png)

按开发集单起点 GP 四分位切分后，LEHD 聚类最高分组的两批有效根为 33 / 30 张，A、B 明显获胜数为 32 比 1 与 26 比 3，组内秩相关为 0.232 / 0.010。单一 GP_L 在完全同值时无法再区分实例。POMO 双公式相对 GP_P 单公式均未取得任何路径节省。V9 无可靠最优值，未做真实 Gap 匹配。旧档有 opt 的辅助分析单列，未把历史方向扩展成完整矩阵。[分层表](tables/difficulty.csv) · [单公式与辅助对照](tables/prediction.csv)

## 4　两模型分别判定

每批两个模型共享 20,000 次按族分层、完整生成块有放回重抽。每模型四族各有 P、N、相对 A 和相对 B 的收益，加上整体 R。共 34 项标准化偏差的绝对最大值取 95% 分位数，确认和复验分别为 2.897 与 3.008。按共同带的端点先取族内最小再等权平均。表中 W 列为普通配对区间，R 和 U 列为主检验同时带。

{grid(['模型','批次','W [普通 95%]','R [同时 95%]','U [同时 95%]','选 A'],main)}

部分生成族未观察到反方向胜利。它们的 P 或 N 在所有重抽中为零，无法用样本证明其总体结构必为零，所以 W 的联合界记缺失。普通区间为零时也不能用它证明总体上界。对已锁定规则与同一个固定策略逐图相同产生的零收益项，按恒等零处理。无一模型达到两批 W 联合下界超过 0.02% 的条件，也不能用缺失的联合上界作等效性断言。两模型的 R 都通过双批检验，U 均未通过。未计算 U/W。[34 项联合带](tables/joint34.csv) · [支持计数](tables/support.csv) · [机器判定](scientific_verdict.json)

{grid(['模型','批次','全局到族固定','块内 W','去最大 1% 后 W','平均遗憾'],sensitivity)}

每族去除相对族内最佳固定损失最大的 2 张图，按向上取整执行。全局最佳固定与各族最佳固定相同，全局到逐图理想的空间全部来自族内。逐图成本用同一 S 验算，W−U 等于平均遗憾，U≤W。POMO 不存在明显 A 胜的反例，LEHD 的非零空间对少量极端图很敏感。

![可选空间与收益](figures/utility.png)

## 5　相同八条候选下的部署价值

各列为对照减 GP 的平均百分比，正数表示 GP 较省。最佳静态在 dev9 的 A、B、两种混合中锁定。2×4 与 4×2 在各视图共享同一组物理起点。几何规则使用最近邻均值与变异系数、最长 MST 边占比、凸包面积和协方差特征值比。所有线性对照同预算。

{grid(['模型','批次','A','B','最佳静态','2×4','4×2','几何','原始列','原始+GP','置换'],methods)}

POMO 一直使用八视图，LEHD 一直使用八起点。只选各自固定策略即可达到相同质量。用 GP 做逐图选择的附加收益为零。POMO 相对几何和活跃列读出节省约 0.02% 至 0.04%，这些对照偶尔切换到更差的策略，固定 B 同样能做到。LEHD 对几何读出的微小优势在复验普通区间触及零。不能把这些差值归因于 GP 独有的信息。

同族同块联合打乱 GP 向量 2,000 次，各块选择比例完全不变，成本差的分布与解析期望均退化到零。实际选择过程无法从排序中获得回报。[全部基线及配对区间](tables/comparisons.csv) · [置换](tables/permutation.csv) · [尾部误选](tables/errors.csv)

{section}

## 7　反例与数值边界

POMO 两批均无同族异向匹配，也无正误选损失。保留了最接近平局的两张图。LEHD 复验聚类图 #1129 与 #937 的 GP_L 分别是 5.57515 和 5.57137，D 分别为 +0.57416% 和 −0.10396%，读出却都预测约 +0.62%。图 #937 的实际一次八路径预算中 A 碰巧更短，期望却是 B 更好。复验最大误选为 #1326，损失 0.44417%，确认最大误选为 #431，损失 0.18148%。

![LEHD 同族匹配 A](cases/replica9_L_match_A.png)

![LEHD 同族匹配 B](cases/replica9_L_match_B.png)

[案例索引和完整路径](cases/index.csv) · [反向支持情况](cases/support.json) · [最大误选](cases/replica9_L_largest_miss.png)

## 8　可复算范围

- 同步时本地与远端各有 4 个独有提交，快进失败。本地 main 保留 04088a6a，origin/main 已取回 cd0d22a。协议按该提交只读提取，SHA-256 为 `{PROTOCOL}`，V7 关键源文件与该提交核对一致。未提交或推送。
- 32 张 smoke 只用于验收。dev9 共 384 张，confirm9 与 replica9 各 512 张。每块同族 8 张。两模型共享输入、朝向与起点计划。身份排查见[身份表](audit/final_identity.json)，未触及封存正式集。全部 2,304,000 条离线巡回含 smoke 均存档，按原图逐边就近取整、闭合验价。推理用 FP32、关闭 TF32，物理编号顺序合法候选按 softmax 首个最大值选择。近并列见[逐步记录](audit/near_ties.csv)。
- V7 原提取器以 salesperson 1.0.0 生成 85 列，128 张旧图按列完全一致。POMO 活跃并集为 11、23、36、37、38、39、50，LEHD 为 53、55、77。只算活跃列与完整提取在全部新图上最大绝对误差约 2×10⁻¹⁵。D4 重算时 GP_P、GP_P100、GP_L 最大绝对漂移分别为 4.23×10⁻⁶、6.27×10⁻⁶、2.56×10⁻⁶。物理重排最大漂移小于 2.1×10⁻¹³，无策略切换，主读出始终使用原图。[特征核对](audit/feature_validation.csv) · [变换统计](tables/symmetry.csv)
- 独立 CPU 实现通过排序间距与生存概率重建 11 个配置，核对 2,816 个开发及正式矩阵、线性正规方程、所有主重抽与置换。D 最大绝对差 {proof['errors']['D']:.3g}。[复算结果](audit/recompute.json) · [复现命令](README.md) · [运行日志](logs/events.jsonl)
- 这两套冻结模型在 TSP100 和当前四种生成族中支持相对优势排序。跨尺度、真实分布、其他网络及网络内部是否实现相同公式均未检验。作为论文证据，适合报告起点与朝向随机性如何影响事后互补性，以及排序与实际选择收益的分离。"""
    if timing:
        lg=read('audit/ledger.json')
        text+=f"""

## 9　执行与审计索引

从落盘协议副本到汇总约 {lg['elapsed_minutes']:.1f} 分钟，包括实现、计算、核验和等待。两批正式离线推理约 {lg['minutes']['test']:.1f} 分钟，开发与留出在线测速约 {lg['minutes']['timing']:.1f} 分钟。V9 使用 GPU 0，V8 使用 GPU 1，主程序降低 CPU 调度优先级，BLAS 限单线程。开发与两批留出均无缺块，原模型和特征依赖可用。初次历史盘点时发现 Git 中域外精简表缺失，已用本机完整原档复核。补充分歧复核首轮误把矩阵哈希读作文件路径，已改用清单中的 npz 路径重新核验全部分歧，未改动任何矩阵或计时结果。补充报告的 CPU 刷新曾中断（退出码 143），从原记录重新验收。新图没有最优标签，联合界无方差的限制与超出等时容差的配置分别登记。
    
[分模型吞吐和近并列](tables/execution.csv) · [核对 Git 表 23](audit/table23.csv) · [补查 V8 身份](audit/updated_identity.json) · [执行台账](audit/ledger.json) · [全部校验和](SHA256SUMS)"""
    return text+'\n' 

def render(text):
    import markdown
    body=markdown.markdown(text,extensions=['tables','fenced_code'])
    html_doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GP Functional V9</title>
<style>body{max-width:1130px;margin:auto;padding:40px 4vw 80px;color:#163248;font:16px/1.85 "Noto Sans CJK SC",sans-serif}h1,h2,h3{line-height:1.4}h1{font-size:32px}h2{margin-top:46px;padding-top:16px;border-top:2px solid #bed1dc}ol{background:#eef5f7;padding:18px 22px 18px 48px;border-left:4px solid #00746e}li{margin:.45em 0}a{color:#146296;text-underline-offset:3px}img{display:block;max-width:100%;max-height:810px;margin:18px auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:6px 8px;text-align:right;white-space:nowrap;border-bottom:1px solid #d8e3e9}td:first-child,th:first-child{text-align:left}th{background:#153950;color:white}tr:nth-child(even){background:#f4f8fa}code{overflow-wrap:anywhere}div{overflow:auto} @media print{body{font-size:11px;padding:0}table{font-size:9px}td,th{padding:3px}h2,h3{break-after:avoid}img,tr{break-inside:avoid}div{overflow:visible}}</style><body>"""
    write('研究报告.html',html_doc+body.replace('<table>','<div><table>').replace('</table>','</table></div>')+'</body></html>')
    write('研究报告.md',text)

def checksums():
    items=[]
    for base in (SRC,OUT):
        for p in sorted(base.rglob('*')):
            if p.is_file() and not {'cache','__pycache__','.pytest_cache'}.intersection(p.relative_to(base).parts) and p.name not in ('SHA256SUMS','run.lck') and not p.name.startswith('.'):
                if p.name=='all.log':
                    continue
                items.append(digest(p)+'  '+str(p.relative_to(ROOT)))
    write('SHA256SUMS','\n'.join(items)+'\n')
def main(timing=True):
    if timing:
        from . import completion
        completion.main()
    supplement.main()
    figures.main(timing)
    render(compose(timing))
if __name__=='__main__':
    main()

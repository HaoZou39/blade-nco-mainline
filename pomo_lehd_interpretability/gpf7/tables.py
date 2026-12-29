"""Generate the 24 protocol tables with a source index and consistently dimensioned columns."""
from .diagnostics import *
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.dimensions import ColumnDimension
import re,unicodedata
TITLES=re.findall(r'^\d\d (.+)$',(Z/'part_8.txt').read_text().split('必须至少输出以下24张核心表。')[1].split('至少保存20个')[0],re.M)
assert len(TITLES)==24
NOTES=[
'自然与挑战独立编号。挑战按母图计，同一根可匹配不同类别，不能把类别数相加作为独立样本量。',
'每条边乘一百万取最近整数，含前缀及闭环。四格顺序 NE、N0、DE、D0。所有数字均经独立求解。',
'V1 原始 85 维输入。100 起点与单起点严格隔离。完整算子、常量和标准化器见 checks/gp.json。',
'只在开发集拟合，留出集按相同根评价。预测目标用相对最优成本的百分点。负 R² 保留。',
'联合禁用实际耗尽的跨区端点，固定跨区数。净斜率限同图匹配成功子集。来源由两个集合按两种次序平分边际。',
'固定完整跨边集合，禁止全部耗尽的主短边。效应采用母实例等权。新旧分摊之和等于联合价格。',
'阶段性对称成本按根累加。与全局、两步分解属于不同问题，禁止相加。独立核验单资源无价但联合有价的事件。',
'先按窗口识别，再按动作去重。下表事件数及均值按窗口统计，不能直接加总。互斥成本见表 07。',
'原始 B 标签允许重叠。rate 为取最近邻概率，hit 为全合法集最优命中。B4 要求同侧，B4any 扩展到所有方向。',
'历史 V5、V6 与 V7 是不同面板。最后三项按 6 种顺序平均拆解困难组减普通组的 B4 损失差，仅 V7 计算。',
'分层子集。容差以全局最优成本的百分点计，positive 指仍须等待。只有完成搜索的状态参与平均。',
'C1 为主，C0 独列。C2、C3、C4 为补充。方向指 M_A 大于 M_B，双中要求两侧最优，翻号指 M_A 正且 M_B 负。',
'同侧对称 10NN 边。端点职责保持。C2 至 C4 为补充。主自然资源表使用全图最短 N 条的同侧部分。',
'M1 普通反转，M2 仅职责变化，M3 中性，M6 局部保护失败，M8 禁止后仍反转。非反转组的方向只描述符号。',
'按 8 个预设阶段平均。tail 表示本步之后的损失，gap 表示完整巡回。启发式也在同一合法前缀上运行。',
'只动已访点为冻结设计。联合移动允许价格变化，限补充。θ 为标准化高减低响应，net 为扣除中性变化。平均行两模型等权。',
'挑战八方向含原始方向。稳定要求两侧物理决策均保持。七种其他变换的单侧改选率与节点重排另列。',
'固定实际跨边，依次固定段端点配对、段成员和段内顺序。后三项闭合到内部路径损失。',
'冻结读出。AUC 与双侧命中分别衡量排序和阈值性能。pair_R2 为同图差分 R²。类别和连续目标不适用项留空。',
'POMO 输出按 A 减 B 定向，Head 从 0 编号。Attention 与 Value 为对称分摊，重新归一化项已包含在 Attention 内。',
'层号按 D1 至 D6。proxy 是最终线性投影的中间值。route 为该层远端到候选路径替换的双向偏好迁移，按开发 SD 标准化。',
'两侧正确子集与完整样本分开。正代价表示受体受损。普通和中性供体按输出投影尺度匹配。恢复原消息是实现核验。',
'多起点与 D4 择优分开。跨规模以独立生成图为单位，TSPLIB46 全部按官方整数 EUC_2D 复跑。扩展不替代主任务。',
'确认与复验各自进行 Holm 八项校正。区间为 10000 次配对区块重采样。OOD 仅描述。六级证据分别判断。']
H=['LEHD 端点净斜率','POMO 短边净斜率','LEHD 角色辨别下降','端点响应减中性','端点相对普通的额外代价','全局条件调节','路径迁移超额','知识轴额外损伤']
EVIDENCE=[
('L1','外部困难度关系','支持','两模型冻结 GP 与结构损失有留出关联，组合基线亦有效。'),
('L2','结构化成本定位','支持','联合价格与分步成本闭合。不同分解分开报告。'),
('L3','受控行为响应','支持，限状态操作','单远端交换可反转职责和最优动作。神经行为也会响应，尚未隔离职责本身。'),
('L4','原生计算路径','支持','POMO 八头重建，LEHD D5 对候选的路径有双向干预效应。'),
('L5','知识特异性内部作用','未确立','普通翻转也有路径迁移，H8 两批方向不同，缺少稳定的选择性。'),
('L6','自然求解损失联系','成本支持，机制份额未识别','自然职责事件代价可复算，受控路径未稳定修复自然错误。')]
OUT=Z/'tables'
zh={'phase':'面板','i':'根序号','k':'模型','role':'职责','kind':'类别','tier':'等级','model':'模型','target':'目标','method':'方法','key':'指标','n':'样本数','blocks':'区块','estimate':'估计','low':'95% 下限','high':'95% 上限','zero':'零值率','unit':'单位','p':'原始 p','holm':'Holm p','status':'状态','support':'支持比例','loo_min':'删块最小','loo_max':'删块最大','finite_p':'有限区块 p','case':'案例状态','prefix':'前缀','local':'即时优势','future':'未来项','price':'价格','permutations':'全排列数','independent':'独立验证','best':'最佳损失','optimal':'最优动作','max_error':'最大误差','minimum':'最小值','maximum':'最大值','nval':'不同预测值','active':'输入下标','scale':'尺度','seed':'种子','exposed':'暴露根','events':'事件数','errors':'取NN错误数','taken':'选NN次数','rate':'选NN率','exposure':'每根暴露','severity':'单次代价','loss':'损失 pp','hit':'最优命中率','label':'标签','all_cost':'全动作代价','wait':'平均等待','new':'上步新生率','roots':'根数','group':'分类','origin':'来源','first':'进入损失','leave':'离开损失','rest':'其余损失','overlap':'窗口重叠率','eps':'容差 pp','complete':'完成数','mean':'均值','positive':'正值比例','still_taken':'仍须等时取NN率','direction':'方向命中率','delta':'平均分差响应','median':'中位响应','flip':'分差翻号率','A':'A 命中','B':'B 命中','B_nn':'B 选NN','both':'双侧命中','changed':'改选率','third':'第三候选率','boundary':'强度不足标志','rankA':'A 中 n 排名','rankB':'B 中 n 排名','src':'前缀来源','gap':'完整 Gap pp','rpp':'动作损失 pp','cross':'跨阈值','delta_h':'h 剂量','disc':'辨别变化','neutral_n':'中性配对数','neutral':'中性响应','net':'扣除中性','slope':'单位 h 响应','stable':'双侧稳定','shift':'至少一侧改选','mean_both':'方向均双中','worst':'最差损失','site':'位置','precision':'精确率','recall':'召回率','paired_correct':'双侧读出正确','balanced':'平衡准确率','constant':'不变率','head':'头编号','content':'内容贡献','attention':'权重贡献','redistribution':'重分配','alignment':'对齐','layer':'解码层','msg':'远端消息变化','response':'候选变化范数','route':'局部路径','cur':'当前端点','home':'回程端点','common':'共同候选','ff':'前馈','subset':'子集','op':'操作','dose':'实际剂量','transfer':'双向迁移 SD','drop':'双中下降','cost':'代价变化 pp','active_blocks':'有效块数','version':'版本','support_gate':'支持门槛','supported':'统计通过','target_center':'目标中心','rho':'Spearman ρ'}
def readall(s):
    v=[]
    for tag in PHASES:
        z=val(tag,s);z['phase']=tag
        v.append(z)
    return pd.concat(v,ignore_index=True)
def assemble():
    out={};scale=[]
    for tag in ['pilot','dev','cal',*PHASES]:
        r=R/tag;m=meta(tag)
        row=dict(phase=tag,自然母图=len(m),自然区块=m.blockno.nunique(),合格GP贡献=m.G.notna().sum())
        for file,header in [('swap_index.csv','挑战池'),('selection.csv','入选对'),('common.parquet','共同状态决策'),('steps.parquet','原生动作'),('repair.parquet','修复含对照')]:
            if (r/file).is_file():row[header]=len(tab(r/file))
        if (r/'selection.csv').is_file():
            g=tab(r/'selection.csv');row['挑战区块']=g.block.nunique();row['入选母图']=g.i.nunique()
            for kind in ['E1','S1','M1','M3']:
                for tier in ['C0','C1']:row[kind+' '+tier]=sum((g.kind==kind)&(g.tier==tier))
        scale.append(row)
    out[1]=pd.DataFrame(scale)
    y=read('checks/math.json')
    out[2]=pd.DataFrame([dict(**{k:a[k] for k in ['case','prefix','local','future','NE','N0','DE','D0','T','T0','Gamma','price']},optimal=a['optimal'][0][1],最优成本=a['optimal'][0][0],permutations=a['permutations'],independent=a['independent']) for a in y])
    out[3]=tab('checks/gp.csv')
    out[4]=readall('discovery.csv')
    vals=readall('natural_stats.csv');nxt=readall('posthoc_natural_stats.csv')
    def metrics(names):
        r=pd.concat([vals,nxt]);return r.loc[r.key.isin(names),['phase','key','estimate','low','high','unit','n','blocks','zero','loo_min','loo_max']].sort_values(['phase','key'])
    for idx,role,key,label in [(5,'U','H1','endpoint'),(6,'B','H2','internal')]:
        p='z'+role.lower();c='null'+role.lower()
        out[idx]=metrics([key,key+'_'+p,key+'_'+c]+[k+'_'+s for k in 'LP' for s in [label,p,c,'net'+role.lower(),role+'_old',role+'_new','GP_L_'+p,'GP_P_'+p,'G_'+p,'h_'+p,'H_'+p,'ratio_'+p]])
    out[7]=metrics([k+'_'+s for k in 'LP' for s in 'gap stepU stepB residual enter leave window oldB4 newB4 anyB4 overlapped broken'.split()])
    out[8]=readall('detail_two.csv')
    out[9]=readall('Bclasses.csv')
    f=readall('Bclasses.csv');f=f[f.label=='B4'].rename(columns={'N':'roots','taken':'errors'});f['version']=7
    old=tab('checks/historyB4.csv');g=pd.concat([old,f[old.columns]],ignore_index=True)
    mix=[]
    for tag in PHASES:
        for k in 'LP':
            if not (R/tag/f'mix_{k}.json').is_file():continue
            v=read(R/tag/f'mix_{k}.json');mix.append(dict(phase=tag,k=k,H=1,version=7,暴露项=v['exposure'],概率项=v['rate'],单价项=v['severity'],组间总差=v['sum']))
    out[10]=g.merge(pd.DataFrame(mix),on=['phase','k','H','version'],how='left')
    out[11]=readall('detail_near.csv')
    v=readall('companion_pairs')
    ext=v[v.variant.isin(['C2','C3','C4'])].groupby(['phase','k','kind','tier']).agg(n=('i','size'),blocks=('block','nunique'),direction=('correct','mean'),delta=('delta','mean'),median=('delta','median'),flip=('flip','mean'),A=('hitA','mean'),B=('hitB','mean'),B_nn=('takeB','mean'),both=('both','mean'),changed=('change','mean'),third=('third','mean'),loss=('loss','mean'),rankA=('rank_nA','mean'),rankB=('rank_nB','mean'),boundary=('type4','mean')).reset_index()
    q=pd.concat([readall('detail_behavior.csv'),ext],ignore_index=True)
    for j,kind in [(12,['E1']),(13,['S1']),(14,['E2','S2','M1','M2','M3','M6','M8'])]:
        out[j]=q[q.kind.isin(kind)]
    out[15]=readall('detail_common.csv').rename(columns={'future':'本步之后 pp'})
    geom=readall('detail_geometry.csv').assign(干预='只动已访点')
    sup=readall('detail_companion.csv')
    sup=sup[(sup.typ=='total')&sup.band.isin(['positive','cross'])].copy()
    sup['tier']='C1';sup['cross']=sup.band.eq('cross');sup['干预']='联合移动（补充）';sup['k']=sup.k.replace({'avg':'两模型平均'})
    sup=sup.rename(columns={'response':'theta','response_lo':'θ 下限','response_hi':'θ 上限','loss':'cost','dh':'delta_h','T_changed':'B 侧 T 改变率','price_changed':'B 侧价格改变率'})
    sup=sup[[c for c in geom.columns if c in sup]+['θ 下限','θ 上限','B 侧 T 改变率','B 侧价格改变率']]
    out[16]=pd.concat([geom,sup],ignore_index=True).rename(columns={'both':'双侧命中变化','third':'第三候选变化'})
    v=readall('detail_swap_d4.csv')
    h=v[v.family_view.isin(['D4sans0','perm'])].pivot(index=['phase','k','tier','kind'],columns='family_view',values='change').reset_index()
    out[17]=readall('detail_d4.csv').merge(h,on=['phase','k','tier','kind'])
    out[18]=metrics([k+'_'+s for k in 'LP' for s in 'gap count endpoint pair internal connection allocation order zb extraB GP_P_order GP_L_order'.split()])
    z=readall('detail_probe.csv')
    out[19]=z[z.method.eq('ridge')&z.site.isin('strong product P6 heads rand_product glimpse geo_product D0 D1 D2 D3 D4 D5 D6 E geo_D5 geo_D6 rand_D5 rand_D6'.split())].rename(columns={'changed':'真值变化对数'})
    out[20]=readall('detail_heads.csv')
    out[21]=readall('detail_layer.csv')
    usual=readall('detail_necessity.csv').rename(columns={'migration':'transfer'})
    usual['来源']='同图';alt=readall('detail_real_controls.csv');alt['来源']='匹配供体'
    out[22]=pd.concat([usual,alt],ignore_index=True)
    m=readall('detail_multi.csv').melt(id_vars=['phase','k'],var_name='条件',value_name='gap');m['节点']=100
    counts=readall('multi.csv').groupby(['phase','k']).size().rename('n').reset_index()
    m=m.merge(counts,on=['phase','k'])
    x=readall('scale').groupby(['phase','n','k']).agg(gap=('gap','mean'),样本=('i','size')).reset_index().rename(columns={'n':'节点','样本':'n'});x['条件']='跨规模'
    y=tab('tsplib_rerun.parquet').groupby('k').agg(gap=('gap','mean'),n=('name','size')).reset_index();y['phase']='TSPLIB46';y['条件']='原始 EUC_2D'
    u=readall('roots').groupby(['phase','k']).agg(gap=('gap','mean'),n=('i','size')).reset_index();u['条件']='单起点全体';u['节点']=100
    out[23]=pd.concat([u,m,x,y],ignore_index=True)
    f=readall('primary.csv');f['判定对象']=f.key.map(dict(zip(['H'+str(i) for i in range(1,9)],H)))
    f=f[['phase','key','判定对象','estimate','low','high','unit','n','blocks','p','holm','zero','support','finite_p','loo_min','loo_max','support_gate','supported']].copy()
    f['结论']=np.where(f.phase.eq('ood'),'仅探索',np.where(f.supported,'主对比通过','未确立'))
    f['supported']=f.supported.astype('object');f.loc[f.phase.eq('ood'),'supported']=None
    ev=pd.DataFrame(EVIDENCE,columns=['key','判定对象','结论','证据限制']);ev['phase']='跨面板'
    out[24]=pd.concat([f,ev],ignore_index=True)
    return out
def local(frame):
    f=frame.copy()
    if 'phase' in f:
        f=f[['phase']+[k for k in f if k!='phase']]
        f['phase']=f.phase.replace(dict(confirm='确认',replica='复验',ood='分布外',dev='开发',cal='校准',pilot='验收'))
    for col in ['k','model']:
        if col in f:f[col]=f[col].replace(dict(P='POMO',L='LEHD',P100='POMO 100',L100='LEHD 100'))
    return f.rename(columns=zh)
def width(s):return sum(2 if unicodedata.east_asian_width(c) in 'FW' else 1 for c in str(s))
def book(tables):
    wb=Workbook();main=wb.active;main.title='目录'
    def head(sheet,title,subtitle,n):
        sheet.sheet_view.showGridLines=False;sheet.sheet_properties.pageSetUpPr.fitToPage=True;sheet.page_setup.fitToWidth=1;sheet.page_setup.fitToHeight=0;sheet.page_setup.orientation='landscape'
        sheet.merge_cells(start_row=1,start_column=1,end_row=1,end_column=n);sheet.merge_cells(start_row=2,start_column=1,end_row=2,end_column=n)
        for r,label,color,bg in [(1,title,'FFFFFF','163448'),(2,subtitle,'133F4C','DFF0EB')]:
            for i in range(1,n+1):sheet.cell(r,i).fill=PatternFill('solid',fgColor=bg)
            cell=sheet.cell(r,1,label);cell.font=Font(name='Microsoft YaHei',size=15 if r==1 else 10,bold=r==1,color=color)
            cell.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
            sheet.row_dimensions[r].height=35 if r==1 else 41
        sheet.freeze_panes='C5';sheet.print_title_rows='1:4'
    head(main,'GP FUNCTIONAL V7    /    动态结构职责与未来价值','点击表名进入。蓝色表示确认，绿色表示复验，棕色表示分布外。概率范围为 0 至 1。pp 表示相对全局最优巡回长度的百分点。',4)
    main.append([]);main.append(['编号','核心表','记录数','读表提示'])
    for c,s in zip('ABCD',[10,43,12,88]):main.column_dimensions[c].width=s
    names=[]
    for n,t in sorted(tables.items()):
        f=local(t);title=f'{n:02d} '+TITLES[n-1];sheet=wb.create_sheet(title[:31])
        names.append(dict(no=n,title=TITLES[n-1],rows=len(f),csv=f'{n:02d}.csv',note=NOTES[n-1]))
        main.append([n,TITLES[n-1],len(f),NOTES[n-1]])
        main.cell(4+n,2).hyperlink=f"#'{sheet.title}'!A1";main.row_dimensions[4+n].height=46
        for cell in main[4+n]:
            cell.alignment=Alignment(vertical='center',wrap_text=True);cell.font=Font(name='Microsoft YaHei',size=10,bold=cell.column==2,color='0B756A' if cell.column==2 else '173247')
            if n%2:cell.fill=PatternFill('solid',fgColor='F1F6F6')
        head(sheet,title,NOTES[n-1],len(f.columns));sheet.append(['返回目录']);sheet['A3'].hyperlink="#'目录'!A1";sheet['A3'].style='Hyperlink'
        sheet.append(f.columns.to_list());sheet.sheet_properties.tabColor=['1F576F','067466','836437','60457B'][(n-1)//6]
        for j,key in enumerate(f.columns,1):
            w=width(key)+4
            if f[key].dtype=='O':w=max(w,max([width(v) for v in f[key].dropna()]+[0])+3)
            sheet.column_dimensions[get_column_letter(j)].width=min(60,max(13,w))
        for idx,rec in enumerate(f.itertuples(index=False,name=None),5):
            row=[a if pd.notna(a) else None for a in rec];sheet.append(row)
            if n==24:sheet.row_dimensions[idx].height=38
            for j,value in enumerate(row,1):
                cell=sheet.cell(idx,j);cell.font=Font(name='Microsoft YaHei',size=10,color='1C374B')
                if j==1:
                    color={'确认':'E3EFFB','复验':'DEF0EB','分布外':'FAEEDA','跨面板':'ECE5F6'}.get(str(value),'F1F5F6')
                    cell.fill=PatternFill('solid',fgColor=color)
                elif idx%2==0:cell.fill=PatternFill('solid',fgColor='F3F7F8')
                if isinstance(value,float):
                    cell.number_format='0.000000' if f.columns[j-1] in ('原始 p','Holm p','有限区块 p') else '0.0000E+00' if 0<abs(value)<.0001 else '0.0000'
                if n==24:cell.alignment=Alignment(vertical='center',wrap_text=True)
        sheet.auto_filter.ref=f'A4:{get_column_letter(len(f.columns))}{len(f)+4}'
        write(OUT/f'{n:02d}.csv',f.to_csv(index=False).encode('utf-8-sig'))
    for sh in wb:
        sh.row_dimensions[4].height=28
        for c in sh[4]:
            c.fill=PatternFill('solid',fgColor='14685F');c.font=Font(name='Microsoft YaHei',bold=True,color='FFFFFF',size=10);c.alignment=Alignment(vertical='center',horizontal='center')
    table(OUT/'index.csv',names)
    path=Z/'GP_FUNCTIONAL_V7.xlsx';wb.save(path)
    w=load_workbook(path,read_only=True);assert len(w.sheetnames)==25
    for n,sh in enumerate(w.worksheets[1:],1):
        assert sh.max_row==len(tables[n])+4 and sh.max_column==len(tables[n].columns)
    w.close()
if __name__=='__main__':book(assemble())

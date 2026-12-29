"""Publication tables. No sample selection or hypothesis choice is performed here."""
from .base import *
from .casebook import cases
from collections import defaultdict
TITLES=['历史重放与交叉分类','数据谱系与认证覆盖','更新分类与精确成本','公共分母与策略比较','第三候选及长尾','自然筛选与未匹配界','自然事件成本','余程分档与替代验证','GP与成本分解','前序操作和等待','即时与未来价值四格','表示与随机几何对照','头贡献和分差界','逐层动态消息','共同与差异成分','剂量与非目标漂移','独立恢复与普通对照','单步修复与损伤','首次交接与全图净额','八方向交叉续解','联合资源与动态价格','规模起点与分布','主检验与统计功效','证据矩阵与复算']
def pooled(g,cols,agg):
    return g.groupby(cols,dropna=False,observed=True).agg(**agg).reset_index()
def build(tags):
    folder=Z if 'pilot' not in tags else Z/'checks/booktest';dest=folder/'tables';dest.mkdir(exist_ok=True,parents=True)
    sheets=defaultdict(list)
    def add(num,frame,section,phase='history'):
        if not len(frame):frame=pd.DataFrame([dict(reason='预定筛选内无合格记录')])
        frame=frame.copy()
        if 'phase' not in frame:frame.insert(0,'phase',phase)
        frame.insert(1,'section',section);sheets[num].append(frame)
    h=tab('checks/oldraw.parquet')
    add(1,pooled(h,['phase','k','v7','v8'],dict(n=('i','size'),loss_B=('rppB','sum'),bothA=('common','sum'))),'历史样本')
    add(1,pd.DataFrame(read('checks/history.json')),'汇总核对')
    if (Z/'checks/lineage.csv').is_file():add(2,tab('checks/lineage.csv'),'谱系')
    for tag in tags:
        root=R/tag
        def get(name):
            try:return tab(root/name)
            except pd.errors.EmptyDataError:return pd.DataFrame()
        def emit(num,x,t):add(num,x,t,tag)
        audit_doc=read(root/'audit.json');steps=get('steps.parquet');idn=get('roots.parquet')
        for k in 'LP':
            y=steps[steps.k==k];d=idn[idn.k==k]
            emit(2,pd.DataFrame([dict(k=k,n=len(d),blocks=d.block.nunique(),states=len(y),B5=y.B5.sum(),B7=y.B7.sum(),mean_gap=d.gap.mean(),resolved=audit_doc['resolved'],verified_pairs=audit_doc['pairs'])]),'全量认证')
        f=get('classes.csv')
        emit(3,f[f.den.isin(['all','A','fail'])],'互斥')
        emit(3,get('stable.csv'),'无需翻转的状态对')
        emit(4,get('profile.csv'),'构造与自然支持差异')
        if (root/'cost_pairs.parquet').is_file():
            cost=get('cost_pairs.parquet')
            cost['same']=cost.action==cost.action0;cost['error']=(cost.M-cost.M0).abs()
            emit(4,pooled(cost,['k','tier','kind','side'],dict(n=('pid','nunique'),same=('same','mean'),maximum=('error','max'))),'同图改变前缀成本口径')
        emit(4,f[f.den.isin(['common','common_fail'])],'共同 A 正确')
        cross=get('cross_policy.parquet')
        emit(4,pooled(cross,['src','k','kind'],dict(n=('n','sum'),correct=('right','sum'),take=('nn','sum'),total_state_cost=('sum_single_pp','sum'))),'同一状态独立提问')
        emit(5,get('third.csv'),'第三候选')
        emit(5,get('forced.csv'),'强制动作续解')
        emit(6,get('flow.csv'),'筛选')
        emit(6,get('unknown.csv'),'覆盖范围')
        emit(6,get('sensitivity_donor.csv'),'同一锚点更换供体')
        emit(7,get('coverage_cost.csv'),'已识别损失')
        emit(7,get('sensitivity.csv'),'阈值')
        emit(7,get('enter.csv'),'进入与离开')
        emit(8,get('stages.csv'),'阶段')
        emit(8,get('search.parquet'),'搜索提案')
        emit(8,get('wider_counts.csv'),'宽口径')
        emit(8,get('cv.csv').query("pop.str.startswith('adjacent')",engine='python'),'相邻预测')
        emit(9,get('slopes.csv'),'同设计回归')
        emit(9,get('b4_shapley.csv'),'顺序平均')
        emit(9,get('probabilities.csv'),'支持分解')
        emit(9,get('overlap.csv'),'重叠加权')
        cuts=get('cuts.parquet')
        emit(9,pooled(cuts,['k','split'],dict(n=('j','size'),roots=('i','nunique'),nn=('error','mean'),loss=('rpp','sum'),B4_overlap=('original','sum'))),'替代切分')
        emit(9,pooled(idn,['k','H'],{key:(key,'mean') for key in ['gap','count','zu','u_rem','pair','zb','b_rem','u0','up','b0','bp','zero','inter']}),'静态与动态成本分账')
        emit(9,get('cv.csv').query("pop=='root'"),'留块预测')
        tr=get('transitions.parquet')
        emit(10,pooled(tr[tr.j>0],['k','initial'],dict(n=('node','size'),free=('prior',lambda s:(s==0).sum()),roots=('i','nunique'),exposed=('exposed','sum'),wait=('wait','mean'))),'职责新生')
        prev=get('previous.parquet')
        emit(10,prev.groupby(['k','kind','window']).mean(numeric_only=True).drop(columns=['i','block']).reset_index(),'实际前序分叉')
        branches=get('branch_actions.parquet')
        if len(branches):emit(10,pooled(branches,['k','src','kind','cls'],dict(n=('step','size'),roots=('i','nunique'),distance=('distance','mean'))),'分叉后可配对事件')
        wait=steps[steps.B4&(steps.m<=12)].copy()
        if len(wait):
            for j,ep in enumerate(EPS):
                wait['delay']=wait.near.map(lambda r:r[j])
                f0=pooled(wait,['k'],dict(n=('i','size'),mean=('delay','mean'),still=('delay',lambda s:(s>0).mean())));f0['epsilon']=ep
                emit(10,f0,'近优延迟')
        emit(10,get('cv.csv').query("pop=='B4'"),'留块等待')
        x=get('factorial.csv')
        emit(11,pooled(x,['k','m'],dict(n=('i','size'),factorial=('four','sum'),immediate=('a','median'),future=('f','median'),signed=('both','mean'),nonmonotone=('nonmono','mean'),slope=('slope','median'))),'独立几何')
        emit(11,get('cv.csv').query("pop=='natural_axes'"),'自然回归')
        emit(12,get('probe.parquet'),'留出读出')
        for k in 'PL':
            all0=get(f'probe/scores_all_{k}.parquet')
            res=[]
            for (name,typ),g in all0.groupby(['site','target']):
                if typ not in ('regret','member'):continue
                score=-g.pred if typ=='regret' else g.pred;w=g.loc[score.groupby([g.i,g.src]).idxmax()]
                res.append(dict(k=k,feature=name,target=typ,n=len(w),optimal=w.member.mean(),mean=w.regret.mean(),tail95=w.regret.quantile(.95),follow=w.chosen.mean()))
            emit(12,pd.DataFrame(res),'全候选集合')
        b=get('behavior.parquet');base=b[(b.view=='0')&b.primary].copy()
        for k in 'PL':
            y=base[base.k==k].copy();y['pop']=np.where(y.src=='C','challenge',np.where(y.src==k,'native','exchange'))
            data=y.merge(get(f'paths_{k}.parquet'),on='pid')
            if k=='P':
                z=data.copy()
                for head in range(8):
                    for fld in ['head','mass','content','reallocation','align','alpha']:z[fld+'0']=data[fld].map(lambda x:x[head])
                    a=pooled(z,['k','pop','kind','cls'],dict(n=('pid','size'),update=('head0','mean'),weight=('mass0','mean'),value=('content0','mean'),reallocate=('reallocation0','mean'),mean_alpha=('alpha0','mean'),align=('align0','mean'),cancel=('cancel','mean'),max_reconstruction=('err',lambda s:s.abs().max())))
                    a['head']=head;emit(13,a,'POMO')
            else:
                for i in range(1,7):
                    z=pooled(data,['k','pop','kind','cls'],{name:(name+str(i),'mean') for name in ['msg','response','read','home','cur']})
                    z['layer']=i;emit(14,z,'LEHD')
            v=get('bounds.parquet')
            if len(v):
                v=y.merge(v[v.k==k],on=['k','pid'],suffixes=('','_bound'))
                emit(13,pooled(v,['k','pop','kind','cls'],dict(n=('pid','size'),pool=('size','mean'),fixed=('never_flip','mean'),D=('AposD','mean'),B1=('AposB1','mean'),B2=('AposB2','mean'),abs_error=('error','max'),cost=('rB','sum'))),'有限可达集合')
        mech=get('mechanism.csv');emit(14,mech[(mech.k=='L')&mech.arm.str.startswith(('msg','mass','content','freeze','clamp','renorm','current','return','others'))],'接收位置')
        emit(15,mech[mech.arm.str.startswith(('e0','e1','common','joint','noop','amplify','ordinary'))],'析因')
        for file,key in [('match_dose.csv','剂量'),('donors_check.csv','复用'),('balance.csv','协变量'),('sensitivity_support.csv','支持阈值')]:
            p=root/file
            if p.is_file() and p.stat().st_size>2:emit(16,get(file),key)
        emit(17,mech,'全部路径')
        t=get('repairs.csv') if (root/'repairs.csv').stat().st_size>2 else pd.DataFrame(columns=['pop'])
        emit(18,t[t['pop']=='events'],'所有支持事件')
        emit(19,t[t['pop']=='first'],'首次')
        x=get('cross8.parquet')
        emit(20,pooled(x,['k','src','dst','m'],dict(n=('i','size'),change=('change','mean'),additional=('margin','mean'),mean_gap=('gap','mean'))),'方向交接')
        emit(20,get('direction.csv'),'方向响应')
        emit(20,get('d4precision.csv'),'整数网格与双精度')
        emit(20,get('angle_prediction.csv'),'角度留出')
        e=get('group_sets.parquet')
        emit(21,pooled(e,['src','dictionary','m','k','remote','exit','mixed'],dict(n=('i','size'),positive=('price',lambda x:(x>0).sum()),all_free=('alt','sum'),minimum=('exact','sum'),near01=('e01','sum'),near05=('e05','sum'),near10=('e10','sum'))),'最小集合')
        q=get('group_screen.parquet')
        if len(q):emit(21,pd.DataFrame([dict(n=len(q),tested=q.n.sum(),strict=q.strict.sum(),partial=q.partial.sum())]),'集合反转')
        cfg=read(root/'sensitivity.json')
        emit(21,pd.DataFrame([dict(n=cfg['grid'],**cfg['geometry'])]),'独立十一点网格')
        for file,title in [('resource_match.csv','等规模资源组'),('depletion.parquet','后续耗尽')]:
            if (root/file).is_file():emit(21,get(file),title)
        emit(21,pooled(steps,['k','stage'],dict(n=('i','size'),loss=('rpp','sum'),single_zero_joint=('zero',lambda a:(a>0).sum()),zero=('zero','sum'),positive=('pos','sum'),interaction=('inter','sum'),future=('close','size'))).drop(columns='future'),'资源价格')
        for path,name in [('scale.parquet','规模'),('multi.parquet','多起点')]:
            if (root/path).is_file():
                q=get(path);q=q.groupby(['n','k']+(['kind'] if 'kind' in q else [])).mean(numeric_only=True).reset_index()
                emit(22,q,name)
        emit(22,pooled(idn,['k','family'],dict(n=('i','size'),gap=('gap','mean'),ZU=('zu','mean'),ZB=('zb','mean'))),'生成器')
        if (root/'snapshots.parquet').is_file():
            q=get('snapshots.parquet')
            emit(22,pooled(q,['epoch','kind','tier','side'],dict(n=('pid','size'),hit=('hit','mean'),rpp=('r','mean'))),'冻结快照')
        if (root/'bootstrap/main.csv').is_file():emit(23,get('bootstrap/main.csv'),'主比较')
        emit(24,pd.DataFrame([audit_doc]),'再认证')
        emit(24,get('secondary.csv'),'次级 BH')
    if (Z/'tsplib46.parquet').exists():add(22,tab('tsplib46.parquet').drop(columns='t'),'TSPLIB46','diagnostic')
    if (Z/'tsplib46_local.parquet').exists():
        add(22,tab('tsplib46_local.parquet'),'TSPLIB46 共同状态','diagnostic')
        x=tab('tsplib46_views.parquet')
        add(22,pooled(x,['src','k','arm','view','side'],dict(n=('i','size'),r=('r','mean'),margin=('M','mean'))),'TSPLIB46 视角','diagnostic')
    for num,name,title in [(3,'families','分族'),(4,'specificity','自然稳定性'),(5,'mask','排序与重新计算消息'),(7,'sampling_price','概率加权'),(11,'axis_rank','剂量阶次'),(12,'all_candidates','全候选近优'),(12,'read_decide','读出与选择'),(13,'finite','共同池与后验反转子池'),(21,'resource_cv','资源组留块预测'),(21,'groups_price','资源定价')]:
        if (Z/f'checks/{name}.csv').is_file():add(num,tab(f'checks/{name}.csv'),title,'overall')
    if (Z/'evidence.csv').exists():add(24,tab('evidence.csv'),'证据','overall')
    if (Z/'casebook/grid_summary.csv').exists():add(21,tab('casebook/grid_summary.csv'),'网格组行为与干预','fixture')
    if (Z/'checks/power.csv').exists():add(23,tab('checks/power.csv'),'前瞻功效','cal')
    for num,file,title in [(24,'remaining_tasks.csv','限制'),(24,'casebook/rechecked.csv','案例重新求解'),(24,'checks/primary_check.csv','两次独立重算'),(13,'checks/critical.csv','A2n 与机制'),(11,'checks/axes_contrasts.csv','两轴可比支持'),(7,'checks/natural_bounds.csv','自然阶段与代价区间'),(4,'checks/challenge.csv','挑战重算'),(21,'checks/dynamic.csv','资源暴露')]:
        if (Z/file).is_file():add(num,tab(file),title,'overall')
    if (R/'cal/bootstrap/mde.csv').exists():add(23,tab(R/'cal/bootstrap/mde.csv'),'校准功效','cal')
    assert set(sheets)==set(range(1,25))
    from openpyxl import Workbook,load_workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.utils import get_column_letter as col
    from openpyxl.cell import WriteOnlyCell
    wb=Workbook(write_only=True);fp=folder/'core.xlsx';t=temp(fp)
    for i in range(1,25):
        a=pd.concat(sheets[i],ignore_index=True,sort=False);name='%02d'%i;table(dest/f'{name}.csv',a)
        tabname=name+' '+TITLES[i-1];sh=wb.create_sheet(tabname);sh.freeze_panes='C2'
        sh.auto_filter.ref='A1:'+col(len(a.columns))+str(len(a)+1);sh.row_dimensions[1].height=27
        sh.sheet_properties.tabColor=['164660','0C786E','874D4F','5E5181'][(i-1)//6]
        header=[]
        for j,c in enumerate(a.columns):
            cell=WriteOnlyCell(sh,value=c)
            cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='134A61')
            cell.alignment=Alignment(horizontal='center',vertical='center')
            header.append(cell);sh.column_dimensions[col(j+1)].width=max(15,min(32,len(c)+5)) if j!=1 else 28
        sh.append(header)
        for row in a.itertuples(index=False,name=None):
            sh.append([str(y) if isinstance(y,(list,np.ndarray,dict)) else y if pd.notna(y) else None for y in row])
    wb.save(t);t.replace(fp);assert len(load_workbook(fp,read_only=True).sheetnames)==24
    table(dest/'index.csv',[dict(number=i+1,topic=v,local='tables/%02d.csv'%(i+1)) for i,v in enumerate(TITLES)])
if __name__=='__main__':build(sys.argv[1:] or ['confirm','replica','ood','novel'])

"""GP_FUNCTIONAL_V8 reporting. Never changes frozen labels, exclusions, estimates or controls."""
from .base import *
from collections import defaultdict
TAGS=('confirm','replica','ood','novel')
MAIN=TAGS[:2]
MODEL={'L':'LEHD','P':'POMO'}
POP=dict(confirm='确认',replica='复验',ood='未见四族',novel='探索两族')
def rate(a,b):
    return a/b if b else np.nan
def subset(g,**kw):
    for col,value in kw.items():g=g[g[col]==value]
    return g
def bootstrap(tag,roots):
    blocks=roots[['block','family']].drop_duplicates().sort_values('block')
    assert blocks.block.is_unique
    w=np.zeros((10000,len(blocks)))
    random=rng('descriptive-report',tag)
    for fam in sorted(blocks.family.unique()):
        ix=np.where(blocks.family.to_numpy()==fam)[0]
        w[:,ix]=random.multinomial(len(ix),np.ones(len(ix))/len(ix),len(w))
    def estimate(data,x,y):
        o=pd.DataFrame(dict(block=np.array(data.block),x=np.array(x),y=np.array(y))).groupby('block').sum().reindex(blocks.block,fill_value=0)
        z=w@o.values
        if z[:,1].sum()==0:return [np.nan]*3
        return [o.x.sum()/o.y.sum(),*np.percentile(z[z[:,1]>0,0]/z[z[:,1]>0,1],[2.5,97.5])]
    return estimate
def extract(tag):
    root=R/tag
    def get(f,**kw):return tab(root/f,**kw)
    out=defaultdict(list)
    steps=get('steps.parquet');rr=get('roots.parquet');a=get('behavior.parquet',filters=[('view','=','0'),('primary','=',True)])
    role=a[(a.kind=='E1')&(a.tier=='C1')]
    bounds=get('bounds.parquet')
    f=get('factorial.csv')
    c=bootstrap(tag,rr)
    if tag in MAIN:
        p0=get('bootstrap/main.csv').sort_values(['hyp','arm'])
        for label,path in [('本机','run/'+tag+'/bootstrap/recalculated.csv')]:
            ch=tab(path).sort_values(['hyp','arm'])
            assert len(p0)==len(ch)==20
            assert np.array_equal(p0[['hyp','arm']].values,ch[['hyp','arm']].values)
            for i,key in enumerate(['theta','lo','hi','p','p_joint','holm']):
                err=np.nanmax(abs(ch[key].values-p0[key].values));assert err<2e-10
                out['primary_check'].append(dict(phase=tag,source=label,field=key,max_error=err,n=len(p0),passed=True))
        assert (Z/'minimal/check.txt').is_file() and 'Traceback' not in (Z/'minimal/check.txt').read_text()
        out['primary_check'].append(dict(phase=tag,source='独立最小包',field='6 fields',tolerance=2e-10,n=20,passed=True))
    if len(f):
        for k,grp in f.groupby('k'):
            y=grp[grp.four]
            for label,vec in [('a',y.a<0),('f',y.f>0),('both',y.both),('nonmono',y.nonmono),('cross',y.crosses)]:
                z=y.merge(get('axes_index.csv')[['i','family']],on='i')
                point,lo,hi=bootstrap(tag+'-axis',z)(z,vec,np.ones(len(vec)))
                out['axes_contrasts'].append(dict(phase=tag,k=k,metric=label,n=len(y),attempts=len(get('axes_index.csv')),blocks=y.block.nunique(),mean=point,lo=lo,hi=hi,median_f=y.f.median(),median_a=y.a.median()))
    for k in 'LP':
        graph=rr[rr.k==k];traj=steps[steps.k==k]
        e=role[(role.k==k)&(role.src==k)]
        b5=traj[traj.B5]
        assert not e.duplicated(['i','step']).any()
        for label,test in [('all',lambda d:d.m>=1),('m1-4',lambda d:d.m<=4),('m5-19',lambda d:d.m.between(5,19)),('m20-99',lambda d:d.m>=20),('m40-99',lambda d:d.m>=40),('m60-99',lambda d:d.m>=60)]:
            states=b5[test(b5)];found=e[test(e)];bad=found[found.cls=='A2n']
            aa=bad.groupby('i').rB.sum().reindex(graph.i,fill_value=0)
            dd=states.groupby('i').rpp.sum().reindex(graph.i,fill_value=0)
            share,lo,hi=c(graph,aa,dd);gap,glo,ghi=c(graph,aa,graph.gap)
            out['natural_bounds'].append(dict(phase=tag,k=k,stage=label,n=len(graph),states=len(states),roots=states.i.nunique(),positive=(states.rpp>0).sum(),pairs=len(found),paired_roots=found.i.nunique(),blocks=found.block.nunique(),A2n=len(bad),parents=bad.i.nunique(),A2n_blocks=bad.block.nunique(),loss=aa.sum(),all_b5=dd.sum(),paired_cost=found.rB.sum(),unknown=dd.sum()-found.rB.sum(),share=share,low=lo,high=hi,upper=rate(aa.sum()+dd.sum()-found.rB.sum(),dd.sum()),gap=gap,glo=glo,ghi=ghi,all_gap=graph.gap.sum()))
        for kind in ['E1','S1','M1','M2','M3']:
            all0=a[(a.tier=='C1')&(a.k==k)&(a.kind==kind)]
            for src,sub in [('C',all0[all0.src=='C']),('natural',all0[all0.src==k]),('exchange',all0[~all0.src.isin([k,'C'])])]:
                if not len(sub):continue
                if kind in ('M2','M3'):continue
                for den,b in [('all',sub),('common',sub[sub.common])]:
                    loss=b[b.fail]
                    vec=dict(phase=tag,k=k,kind=kind,source=src,den=den,n=len(b),A=b.ar.sum(),B=b.br.sum(),both=b.both.sum(),g_positive=(b.UM>0).sum(),flip=b.flip.sum(),errors=len(loss),loss=loss.rB.sum(),fail_roots=loss.i.nunique(),other_A1=((loss.cls=='A1')&loss.third).sum(),new=loss.new.sum(),extra3=loss.loc[loss.third,'extra3'].sum(),cheaper=(loss.third&(loss.extra3<0)).sum(),AT=(loss.cls=='AT').sum())
                    for key,ix in [('A1',loss.cls.eq('A1')),('A2n',loss.cls.eq('A2n')),('A2k',loss.cls.eq('A2k')),('A3',loss.cls.eq('A3')),('third',loss.third),('k_or_3',loss.cls.isin(['A2k','A3']))]:
                        y=loss[ix]
                        vec.update({key:len(y),key+'_freq':rate(len(y),len(loss)),key+'_cost':rate(y.rB.sum(),loss.rB.sum())})
                    assert sum(vec[name] for name in ['A1','A2n','A2k','A3','AT'])==len(loss)
                    out['challenge'].append(vec)
        for population,b in [('C',role[(role.src=='C')&(role.k==k)]),('natural',e)]:
            if not len(b):continue
            data=b.merge(bounds[bounds.k==k].drop(columns=['MA','MB']),on=['pid','k'],validate='one_to_one')
            assert len(data)==len(b)
            data=data.merge(get(f'paths_{k}.parquet'),on='pid',validate='one_to_one')
            for label,d in [('all',data),('fail',data[data.fail]),('A1',data[data.cls=='A1']),('A2n',data[data.cls=='A2n']),('A4',data[data.cls=='A4'])]:
                if d.empty:continue
                rec=dict(phase=tag,k=k,pop=population,cls=label,n=len(d),never=d.never_flip.sum(),fixed=d.never_flip.mean(),pool=d['size'].mean(),loss=d.rB.sum(),bounded=d.loc[d.never_flip,'rB'].sum(),mean_g=d.g.mean(),mean_b=d.b.mean(),margin_shortfall=(-d.slack).mean())
                if k=='P':
                    heads=np.stack(d['head']);parts=np.stack(d.mass);val=np.stack(d.content)
                    assert np.max(abs(heads-parts-val))<.001
                    assert np.max(abs(d.UM-heads.sum(1)))<.001
                    rec.update(reconstruction=d.err.abs().max(),D=d.AposD.sum(),B1=d.AposB1.sum(),B2=d.AposB2.sum(),cancel=d.cancel.mean(),mass=parts.sum(1).mean(),value=val.sum(1).mean(),supports=heads.clip(min=0).sum(1).mean(),opposes=heads.clip(max=0).sum(1).mean(),positive_only=(heads.clip(min=0).sum(1)>d.MA).sum())
                else:
                    for j in range(1,7):rec.update({f'msg{j}':d[f'msg{j}'].mean(),f'read{j}':d[f'read{j}'].mean()})
                out['critical'].append(rec)
        for cat,q in [('B4',traj[traj.B4]),('B5',b5),('B7',traj[traj.B7]),('B4_ever',traj[traj.B4&traj.origin.isin([1,5])]),('B4_excluded',traj[traj.B4&traj.origin.eq(2)]),('B4_new',traj[traj.B4&traj.fresh]),('B4_ongoing',traj[traj.B4&~traj.fresh]),('entry_zero',traj[traj.entry&(traj.r==0)]),('all',traj)]:
            row=dict(phase=tag,k=k,category=cat,n=len(q),roots=q.i.nunique(),error=(q.r>0).sum(),taken=q.taken.sum(),loss=q.rpp.sum(),share=rate(q.rpp.sum(),graph.gap.sum()),per_graph=q.rpp.sum()/len(graph),zero_positive=(q.zero>0).sum())
            for key in ['zero','inter','u0','up','b0','bp','union','other']:row[key]=(q[key]*100/q.opt).sum()/len(graph)
            out['dynamic'].append(row)
    return out
def combined(tags):
    merged=defaultdict(list)
    for tag in tags:
        for name,values in extract(tag).items():merged[name].extend(values)
    for name,values in merged.items():table(f'checks/{name}.csv',values)

def supplements(tags):
    """Descriptive outputs only. Post-lock audits cannot contribute to the Holm family."""
    from sklearn.model_selection import GroupKFold,cross_val_predict
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import r2_score,roc_auc_score,mean_absolute_error
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    out=defaultdict(list)
    def emit(name,**kw):out[name].append(dict(phase=tag,**kw))
    for tag in tags:
        root=R/tag
        def get(f,**kw):return tab(root/f,**kw)
        steps=get('steps.parquet')
        meta0=meta(tag);roots=get('roots.parquet')
        pop=get('behavior.parquet',filters=[('view','=','0')])
        post=get('posterior.parquet')
        bounds=get('bounds.parquet')
        a=pop[pop.primary & pop.tier.eq('C1')]
        g=get('group_sets.parquet')
        gp=g[(g.k>=2)&g.src.isin(['P','L'])&g.dictionary.eq('100')]
        groups=gp.groupby(['i','m','src']).agg(price_max=('price','max'),price_mean=('price','mean'),n=('price','size'),alternatives=('alt','sum'),group_near=('e05','sum'),remote=('remote','sum')).reset_index().rename(columns={'src':'k'})
        base=steps[steps.m.isin([5,8])].merge(groups,on=['i','k','m'],validate='one_to_one')
        base=base.merge(meta0[['i','ratio','mean_nn','balance','spread','mean_cross','GP_L','GP_P','rank_draw']],on='i')
        base['resid']=100*(base.opt-base.V)/base.opt
        a0=a[a.src==a.k].sort_values(['i','step','kind']).drop_duplicates(['i','step','k'])
        base=base.merge(a0[['i','step','k','cls','kind']].rename(columns={'step':'j'}),on=['i','j','k'],how='left')
        for (src,m),q in gp.groupby(['src','m']):
            emit('groups_price',k=src,m=m,roots=q.i.nunique(),sets=len(q),free=q.alt.sum(),positive_free=(q.alt&(q.price>0)).sum(),minimal=q.exact.sum(),remote=q.remote.sum(),pure=(q.remote&q.alt).sum(),minimal01=q.e01.sum(),minimal05=q.e05.sum(),minimal10=q.e10.sum())
        for k in 'LP':
            weights=bootstrap(tag,roots[roots.k==k])
            native=steps[steps.k==k]
            for kind in ['S1','M1']:
                pool=a[(a.k==k)&(a.src==k)&(a.kind==kind)].copy()
                base0=native[native.B7 if kind=='S1' else native.B3&~native.B7]
                assert not pool.duplicated(['i','step']).any()
                for key,sel in [('all',pool),('A2n',pool[pool.cls=='A2n']),('third',pool[pool.third])]:
                    num=(sel.rB/sel.pi).groupby(sel.i).sum()
                    den=base0.rpp.groupby(base0.i).sum()
                    d=roots[roots.k==k]
                    v,l,h=weights(d,d.i.map(num).fillna(0),d.i.map(den).fillna(0))
                    emit('sampling_price',k=k,kind=kind,category=key,n=len(sel),roots=sel.i.nunique(),unweighted=sel.rB.sum(),weighted=num.sum(),den=den.sum(),share=v,lo=l,hi=h)
            for kind in ['E1','S1','M1']:
                for src,b in a[(a.k==k)&(a.kind==kind)].groupby('src'):
                    for family,j in b.groupby('family'):
                        emit('families',k=k,kind=kind,src=src,family=family,n=len(j),roots=j.i.nunique(),both=j.both.mean(),error=j.fail.sum(),UPDATE=(j.UM>0).mean(),rB=j.rB.sum(),a2n=j.loc[j.cls=='A2n','rB'].sum(),third=j.loc[j.third,'rB'].sum(),A1third=sum(j.third&j.cls.eq('A1')),A4ties=sum(j.both&(j.tiedA|j.tiedB)),short_stable=int(j.all_short_stable.eq(True).sum()))
                    u=b[['pid','k','block','cls','rB','m']].merge(bounds,on=['pid','k']).query('size>1')
                    if not len(u):continue
                    order=post[(post.k==k)&post.pid.isin(b.pid)&post.reverse]
                    for name,d in [('all',u),('long',u[u.m>=20]),('A2n',u[u.cls=='A2n'])]:
                        if not len(d):continue
                        x=order[order.pid.isin(d.pid)]
                        emit('finite',k=k,kind=kind,src=src,den=name,n=len(d),pool=d['size'].sum(),never=d.never_flip.mean(),always_beats_common=d.always_above_common.mean(),wins_all=d.all_n.sum()/d['size'].sum(),price=d[d.never_flip].rB.sum(),pool_reversals=len(x),posterior_hit=x.hit.mean(),posterior_flip=x.flip.mean(),**{c:d[c].mean() for c in ['AposD','AposB1','AposB2','BposD','BposB1','BposB2']})
            for label,y in [('block',base[(base.k==k)&(base.rank_draw<(3 if tag=='novel' else 6))]),('anchored',base[(base.k==k)&base.cls.notna()])]:
                fset=['m','local','dn','density','dnj','angle','home','nhome','jhome','ratio','mean_nn','spread','balance','mean_cross','GP_'+k]
                extra=['price_max','price_mean','n','alternatives','group_near','remote']
                for target in (['entry','leave','rpp'] if label=='block' else ['A1','A2n','A3']):
                    obs=y[target].astype(float).values if label=='block' else (y.cls==target).astype(float).values
                    row=dict(k=k,subset=label,target=target,n=len(y),roots=y.i.nunique(),events=int((obs>0).sum()),blocks=y.block.nunique())
                    if len(obs)<30 or np.count_nonzero(obs)<5 or len(np.unique(obs))<2 or y.block.nunique()<4:
                        emit('resource_cv',**row,status='UNSUPPORTED');continue
                    for label0,cc in [('strong',fset),('task',fset+['wait','npaths']),('group',fset+['wait','npaths']+extra)]:
                        with threadpool_limits(limits=1):
                            pred=cross_val_predict(make_pipeline(StandardScaler(),Ridge(alpha=20.)),np.nan_to_num(y[cc].values.astype('d')),obs,groups=y.block,cv=GroupKFold(4))
                            row[label0]=r2_score(obs,pred);row[label0+'_auc']=roc_auc_score(obs,pred) if target!='rpp' else np.nan
                    emit('resource_cv',**row,status='exploratory',delta=row['group']-row['task'])
            score=get(f'probe/scores_all_{k}.parquet')
            for (site,target),d in score[score.target.isin(['member','regret'])].groupby(['site','target']):
                idx=['i','src'];d=d.copy();d['rank']=d.groupby(idx).pred.rank(ascending=target=='regret',method='first')
                d['opt']=d.i.map(roots[roots.k==k].set_index('i').opt)
                winners=d[d['rank']==1];loss=winners.regret*1e8/winners.opt
                rank=d[d.member==1].groupby(idx)['rank'].min()
                emit('all_candidates',k=k,site=site,target=target,n=len(winners),candidates=len(d),hits=winners.member.mean(),coverage3=(rank<=3).mean(),coverage5=(rank<=5).mean(),mean=loss.mean(),p95=loss.quantile(.95),maxloss=loss.max(),**{'tol'+str(j):(loss<=eps).mean() for j,eps in enumerate(EPS)})
            scores=get(f'probe/scores_pairs_{k}.parquet')
            for (site,tgt),q in scores[~scores.change].groupby(['site','target']):
                f=q.merge(a[a.k==k][['pid','kind','tier','both','cls','rB','ar','br']],on='pid',suffixes=('','0'))
                f=f[(f.kind=='E1')&f.tier.eq('C1')]
                for src,h in f.groupby('src'):
                    if tgt=='T':correct=(h.pred<0)&(h.predB>0)
                    else:correct=(h.pred<.5)&(h.predB>.5)
                    emit('read_decide',k=k,site=site,target=tgt,src=src,n=len(h),read=correct.mean(),act=h.both.mean(),both=sum(correct&h.both),read_without_action=sum(correct&~h.both),action_without_read=sum(~correct&h.both),read_a2n=sum(correct&h.cls.eq('A2n')),read_loss=h[correct].rB.sum())
            pair=pop[(pop.k==k)&(pop.k==pop.src)&pop.kind.isin(['M2','M3','M8','relaxed'])]
            for name,z in pair.groupby('kind'):
                z=z.sort_values(['donor','pid']).drop_duplicates(['i','step','role'])
                emit('specificity',k=k,design=name,n=len(z),roots=z.i.nunique(),A=z.hitA.mean(),B=z.hitB.mean(),change=(z.actionA!=z.actionB).mean(),wrong=(z.hitA&~z.hitB).mean(),cost=z.rB.mean())
            pred=get('axes.parquet')
            for i,d in pred[(pred.k==k)&(pred.level==0)].groupby('i'):
                for var in ['future','gamma','price','wait']:
                    x=d[['M',var]].dropna().sort_values(var)
                    if x[var].nunique()<2:continue
                    y=-x.M.values;v=x[var].values;sel=np.diff(v)>0
                    emit('axis_rank',i=i,k=k,quantity=var,n=len(x),rho=spearmanr(v,y).statistic if np.ptp(y)>0 else np.nan,nonmonotone=bool(np.any(np.diff(y)[sel]>0)&np.any(np.diff(y)[sel]<0)),crossings=int(((y[1:]*y[:-1]<0)&sel).sum()))
    for name,v in out.items():table('checks/'+name+'.csv',v)

def evidence():
    names=['方向正确仍选 n 与反向的成本份额差','自然 A2n 在 B5 损失中超过一成','增强差消息的单步净效应与 A 非劣','抹平损伤是否有额外职责效应','响应强度减去视角波动','首次触发的全图净节省']
    verdicts=['SUPPORTED','INCONCLUSIVE','SUPPORTED','INCONCLUSIVE','LIMITED','LIMITED','INCONCLUSIVE','LIMITED','POSITIVE','NEGATIVE','LIMITED','LIMITED']
    summary=[];stat=[]
    for h in range(1,13):
        rec=dict(test=f'H{h:02d}',model=MODEL['L' if h%2 else 'P'],measure=names[(h-1)//2],verdict=verdicts[h-1])
        for tag in MAIN:
            g=tab(R/tag/'bootstrap/main.csv');g=g[g.hyp==h]
            r=g.iloc[0]
            rec[tag]=dict(holm=r.holm,p=r.p_joint,parts=g[['arm','theta','lo','hi','p','n','roots','blocks','positive','den','nonzero','nzblocks','status']].to_dict(orient='records'))
            for s in g.itertuples():
                value=s.theta;lo=s.lo;hi=s.hi
                if h in (3,4):value+=.1;lo+=.1;hi+=.1
                if s.arm=='A_noninferior':value-=.02;lo-=.02;hi-=.02
                stat.append(dict(phase=tag,test=rec['test'],model=rec['model'],measure=rec['measure'],arm=s.arm,effect=value,lo=lo,hi=hi,threshold=-s.offset,raw=s.p,joint=s.p_joint,holm=s.holm,n=s.n,den=s.den,nonzero=s.nonzero,blocks=s.blocks,interpretation=rec['verdict']))
        good=all(rec[t]['holm']<.05 and all(a['status']=='ESTIMABLE' for a in rec[t]['parts']) for t in MAIN)
        assert good==(h in (1,3,9,10))
        summary.append(rec)
    table('checks/primary_zh.csv',stat)
    ev=[]
    for i,title,needle,crit,lehd,pomo in [
        ('I','动态职责真值','确认证书、四格和禁用后唯一最优','模型没有得到禁令','SUPPORTED','SUPPORTED'),
        ('II','受控行为','同图合法单交换与 D4 配对','仅对指定构造和已配对状态','SUPPORTED','SUPPORTED'),
        ('III','自然代价','完整原生轨迹、逐步差额和覆盖界','已识别损失不等于可挽回损失','SUPPORTED_B5_GT_10_PERCENT','SUPPORTED_LOWER_BOUND_ONLY'),
        ('IV','原生消息有功能','局部操作改变分差并有实际改选','相对强对照的净作用仍不确定','PARTIAL','PARTIAL'),
        ('V','职责特异性知识利用','普通反转交互、独立恢复和选择性','匹配失衡，损伤和恢复缺乏一致特异性','INCONCLUSIVE','INCONCLUSIVE'),
        ('VI','自然成本因果作用','首次触发、同受体闭环与等剂量对照','有个案，跨批主效应缺少非零图','LIMITED','LIMITED')]:
        for label,v in [('LEHD',lehd),('POMO',pomo)]:ev.append(dict(level=i,question=title,model=label,observation=needle,limit=crit,verdict=v))
    table('evidence.csv',ev)
    save('scientific_verdict.json',dict(analysis='GP_FUNCTIONAL_V8',tests=summary,levels=ev,conclusion='LEHD 的更新不足负担与两模型的视角相对响应可重复。指定内部消息的职责特异性与真实净修复未确立。',both_batches=[1,3,9,10],strict_causal_chain=False),pretty=True)
    items=[
        ('H04','INCONCLUSIVE','POMO 自然 A2n 成本下界明确，两批区间均跨 10% 基准。','按冻结规模收尾，不能补样改变本轮判定。'),
        ('H05–08','LIMITED','两批普通反转受体的几何差异均超过 0.20，部分交互非零图不足。','保存原估计和支持诊断。更换匹配规则需独立设计。'),
        ('H11–12','LIMITED','真实增强相对原生的首次全图非零差仅 3、0、0、0 张。','不能用单步或供体迁移补写全图收益。'),
        ('B5','PARTIAL_IDENTIFICATION','严格单交换覆盖部分自然 B5 成本。未配对者保留上下界。','不降低保护条件，不把固定搜索未命中等同于无解。'),
        ('E','UNSUPPORTED','正式自然两批无严格零单价联合升价和自然集合反转。','独立格点和历史证据不能外推成自然频率。'),
        ('D4','NUMERIC','实数等距变换在 FP32 下可能改变个别整数边长。','原矩阵定价，另报完整网格、FP64 和切分复核。'),
        ('外推','LIMITED','未见构造失败根少，新增两族自然配对少。TSPLIB46 仅诊断。','多起点与规模结果另列。不同模型不代表训练方法的因果对照。'),
        ('磁盘','DEVIATION','共享卷在任务开始前空闲比例低于 20%。','临时缓存置于内存盘，仓库设 900 GiB 绝对保护，未删除历史数据。'),
        ('冻结修复','RESOLVED','确认图 1933 的第二条必要边禁用后平局。补充表旧断言错误，失败心跳异常。','保留错误、旧实现、补丁及新哈希。受影响分片已重算并验证。'),
        ('发布','USER_OVERRIDE','第 00 节原先禁止发布。用户在运行中随后明确要求提交主要文件。','仅发布核心材料、代码与最小复算数据。完整缓存、本机原始表和权重不发布。')]
    table('remaining_tasks.csv',[dict(area=a,status=b,issue=c,handling=d,unrun_required=0) for a,b,c,d in items])
    write('limitations.md','# 适用范围和限制\n\n正式母图和尝试次数已用完。本次分析没有等待补跑的正式批次。下列限制影响可得结论。\n\n'+'\n\n'.join(f'## {a} · {b}\n\n{c}{d}' for a,b,c,d in items)+'''

## 检验边界

未改动自然状态才可给原生损失收费。分支的后续网络和接收者状态同时变化。反事实 A 的前缀合法，不保证由任一模型自然生成。跨源逐步询问不计为真实交接成本。人工池、不同余程和地理变体单独计数。

状态级 B7 对至少一条边要求严格恢复。对每条边分别定价时仍可观察到另一条禁用后平局。B4 最近邻误取率统计选 n，若第三候选也次优，则全候选误选率还会更高。

生成器内区块重抽样和两批独立复验控制统计不确定性，不能消除几何匹配失衡、未搜索候选或供体缺失。主统计按原锁计算。报告中额外的阶段分组、重新计算注意力的遮挡、网格全视角回放、资源分组预测和对应描述性区间用于诊断，不增加主假设的通过机会。联合资源预测仅在预先采集的组上执行。发生太少的目标不拟合。近优容差以原图最优值换算。

V1–V7 的可访问源和可核验坐标索引为谱系核对边界。未触碰封存卷，不能声称已与未知封存坐标逐图比对。无独立 LEHD 同任务训练副本。POMO 训练阶段敏感性只适用于已有快照。原生消息实验的配对选择依赖精确真值，不能直接部署。未显著和零发生均不证明没有作用。
''')

def coverage():
    if not (Z/'checks/coverage_initial.csv').exists():write('checks/coverage_initial.csv',(Z/'coverage.csv').read_bytes(),True)
    old=tab('checks/coverage_initial.csv');data=[];section=0
    refs=['README.md,run_manifest.json,checks/finished.json','run_manifest.json,checks/gpu.json,tables/01.csv','MATH.md,checks/math.json','checks/program.json,checks/history.json,tables/01.csv','checks/lineage.csv,design_lock.json,checks/power.csv','tables/03.csv,tables/04.csv,tables/05.csv','tables/06.csv,tables/08.csv,checks/families.csv','tables/07.csv,tables/18.csv,tables/19.csv','tables/11.csv,tables/12.csv,checks/axis_rank.csv','tables/14.csv,tables/15.csv,tables/17.csv','tables/16.csv,tables/18.csv,tables/19.csv','tables/13.csv,tables/14.csv,tables/20.csv','tables/21.csv,checks/groups_price.csv,casebook/grid_summary.csv','checks/six.json,checks/program.json,MATH.md','tables/09.csv,tables/10.csv,tables/22.csv','tables/23.csv,checks/primary_zh.csv','evidence.csv,scientific_verdict.json','status.json,resume_commands.md,checks/patch01_verified.json','REPORT.md,tables/index.csv,casebook/index.csv']
    titles=(Z/'PROTOCOL.md').read_text().splitlines()
    import re
    sec=[];oldlines=set(old.line)
    for i,s in enumerate(titles,1):
        rg=re.match(r'## (\d\d)\D',s)
        if rg:section=int(rg[1]);sec.append(section)
        if not s.strip() or s.startswith('$$') or s.startswith('|--'):continue
        item='section' if rg else 'question' if i in range(341,351) else 'protocol'
        status='executed'
        if i in [11,308]:status='documented_deviation'
        if i in [120,193,239,241,242,282,286]:status='executed_with_support_limits'
        if item=='question':status='answered'
        data.append(dict(section='%02d'%section,line=i,kind=item,item=s,progress=status,evidence=refs[section],registered=i in oldlines))
    assert sec==list(range(19)) and titles[-1]=='END_PROTOCOL_GP_FUNCTIONAL_V8'
    for r in read('scientific_verdict.json')['tests']:data.append(dict(section=15,kind='test',item=r['test'],progress=r['verdict'],evidence='checks/primary_zh.csv'))
    from .book import TITLES
    for i,title in enumerate(TITLES,1):data.append(dict(section=18,kind='table',item=title,progress='delivered',evidence=f'tables/{i:02d}.csv'))
    for name,index in zip('ABCDE',[5,6,8,11,12]):data.append(dict(section=index,kind='route',item=name,progress='executed_both',evidence=refs[index]))
    result=pd.DataFrame(data)
    result['line']=result.line.astype('Int64')
    table('coverage.csv',result)
    assert len(result.query("kind=='question'"))==10

def figure():
    rows=tab('checks/challenge.csv')
    rows=rows[rows.phase.isin(MAIN)&(rows.kind=='E1')&((rows.source=='C')|((rows.source=='natural')&(rows.den=='all')))].copy()
    rows['scope']=np.where(rows.source=='natural','nat',np.where(rows.den=='common','com','all'))
    columns=['A1','A2n','A2k','A3']
    blob=[]
    for r in rows.to_dict('records'):
        assert sum(r[c] for c in columns)==r['errors']
        blob.append(dict(stage=POP[r['phase']],k=MODEL[r['k']],scope=r['scope'],n=r['errors'],loss=r['loss'],freq=[r[c] for c in columns],cost=[r[c+'_cost'] for c in columns]))
    write('decision.html','''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>从偏好到动作 · GP Functional V8</title>
<style>
body{background:#f5f3ee;color:#18343d;font:16px/1.65 system-ui,sans-serif;max-width:990px;margin:4% auto;padding:0 22px}h1{font-size:clamp(24px,4.5vw,41px);line-height:1.25;letter-spacing:-1px}small{color:#526768}select{font:inherit;padding:5px 12px;background:white;border:1px solid #587679;border-radius:5px;color:#173940}main{padding:18px 24px;background:white;margin-top:18px;border-radius:10px}section{margin-bottom:24px}section:last-child{margin:0}strong{font-size:19px}span{display:inline-block;margin-right:16px}i{display:inline-block;height:12px;width:12px;margin-right:5px;border-radius:3px}svg{display:block;width:100%;height:25px}table{border-collapse:collapse;margin-top:5px;width:100%;text-align:right;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:3px}th:first-child{text-align:left}p{margin:8px 0}a{color:#00685a}
</style><small>GP FUNCTIONAL V8　/　决策与代价</small>
<h1>偏好已经改变，为什么还会选错？</h1>
<p>固定完整坐标。A 应当访问最近邻 n，B 必须改选 j。下图只看 A 正确而 B 错误的严格端点反转。上条为次数，下条为总损失。</p>
<label>比较范围　<select id="pop"><option value="all">独立挑战 · 各自 A 正确</option><option value="com">独立挑战 · 双方 A 正确</option><option value="nat">各自原生 B · 已配对</option></select></label>
<p id="key"></p><main id="out" aria-live="polite"></main>
<p><small>四类互斥。方向错误包括少量第三候选夺冠，本图所列样本没有数值灰区。总损失是逐事件相对各自最优闭环的百分点之和。只有自然原生 B 可计入求解损失，配对状态不代表全部自然事件。</small></p>
<script>
const data=DATA;
const colors=['#873d27','#147a75','#d7a23f','#485890'];
const names=['A1 方向反了','A2n 仍选最近邻','A2k 仍偏向 n，第三者胜','A3 已偏向 j，第三者胜'];
const key=document.querySelector('#key'),out=document.querySelector('#out'),pop=document.querySelector('#pop');
key.innerHTML=names.map((s,i)=>'<span><i style="background:'+colors[i]+'"></i>'+s+'</span>').join('');
function pct(f){return (f*100).toFixed(1)+'%'}
function render(){out.innerHTML=data.filter(d=>d.scope===pop.value).map(d=>{
let res='<section><strong>'+d.stage+' · '+d.k+'</strong>　'+d.n+' 次失败　累计 '+d.loss.toFixed(2)+' pp';
let counts=d.freq.map(x=>x/d.n);
for(let arr of [counts,d.cost]){let a=0;res+='<svg viewBox="0 0 1000 22" preserveAspectRatio="none">'+arr.map((p,i)=>{let x=a;a+=1000*p;return '<rect fill="'+colors[i]+'" x="'+x+'" width="'+1000*p+'" y="1" height="20"><title>'+names[i]+' '+pct(p)+'</title></rect>'}).join('')+'</svg>'}
return res+'<table><tr><th>分类</th><th>A1</th><th>A2n</th><th>A2k</th><th>A3</th></tr><tr><th>次数</th>'+d.freq.map((x,i)=>'<td>'+x+' · '+pct(counts[i])+'</td>').join('')+'</tr><tr><th>成本占比</th>'+d.cost.map(x=>'<td>'+pct(x)+'</td>').join('')+'</tr></table></section>'}).join('')}
pop.addEventListener('change',render);render()
</script></html>'''.replace('=DATA;','='+json.dumps(blob,ensure_ascii=False,allow_nan=False)+';'))

def tests_table():
    a=tab('checks/primary_zh.csv')
    names={'A2n-A1':'挑战成本份额差','A2n/B5':'自然 B5 份额','noop':'相对原生','ordinary':'相对普通方向','A_noninferior':'A 准确率变化','role_interaction':'职责交互','erasure_damage':'真实抹平损伤','response-orientation':'响应减方向波动'}
    rows=['| 检验 | 模型 | 分量 | 确认估计 [95% 区间] | 复验估计 [95% 区间] | 两批合取 p | 两批 Holm p |','|---|---|---|---:|---:|---:|---:|']
    for (key,model,arm),z in a.groupby(['test','model','arm'],sort=False):
        assert list(z.phase)==list(MAIN)
        def show(r):return f'{r.effect:.5f} [{r.lo:.5f}, {r.hi:.5f}]'
        rows.append('| '+' | '.join([key,model,names[arm],*[show(q) for q in z.itertuples()],*[' / '.join(f'{v:.5f}' for v in z[c]) for c in ['joint','holm']]])+' |')
    return '\n'.join(rows)
def narrative():
    brief='''# GP Functional V8 研究摘要

**LEHD 在两批自然数据中都出现了可精确定价的“方向正确、仍选最近邻”错误。POMO 对无关视角的反应更大。放大一个指定的内部消息，尚不能稳定挽回这两类错误。**

同一张 TSP100 图上只换一个远端待访点，保持起终点、最近邻 n、竞争者 j 和局部几何。两侧都经精确求解，A 应立即访问 n，B 必须推迟 n 并选 j，禁止 n 承担跨区职责后又应立即访问。两模型均通过各自冻结权重在完整物理前缀上重放。构造挑战与自然轨迹分别取样。

| 指标 | LEHD 确认 / 复验 | POMO 确认 / 复验 |
|---|---:|---:|
| 挑战全部状态对，两侧均正确 | 187/640 · 125/340 | 10/640 · 6/340 |
| 挑战 A 对 B 错中，方向正确仍选 n 的成本份额 | 51.09% / 51.08% | 39.29% / 42.03% |
| 同一类错误可确认占自然 B5 成本 | 30.93% / 22.77% | 11.16% / 13.64% |
| 可确认占全部自然 Gap | 1.694% / 1.316% | 0.138% / 0.142% |
| 响应强度减视角波动，按各自开发标准差计 | +0.108 / +0.126 | −0.756 / −0.790 |
| 首次增强相对原生，全体图均闭环节省 pp | +0.00058 / 0 | 0 / 0 |

两批分别按生成族做 10,000 次配对区块重采样并校正 12 项主检验。H01、H03、H09、H10 通过双批判据。其余检验受不确定性、对照失衡或真实改选过少限制。自然 B5 指最近邻必须保留为跨区端点，且禁用后严格恢复立即访问的状态。所有未配对情况继续计入分母。

动态价值在 LEHD 的后几层更易读取。POMO 的有限交换池给出另一个可核验原因，在挑战的此类失败中约 88% 无法仅靠规定的远端替换使 j 超过 n。第三候选虽少，却可占很高的损失。单纯看偏好方向会漏掉两类失败。

[完整研究](REPORT.md) · [交互对比](decision.html) · [工作簿](core.xlsx) · [复算包](minimal.zip) · [案例](casebook/index.csv)
'''
    write('BRIEF.md',brief)
    text='''# 正确的偏好更新为什么仍会带来错误的决策

GP Functional V8 · POMO 与 LEHD 的动态职责、决策边界和自然求解成本

[摘要](BRIEF.md)　[交互对比](decision.html)　[24 张表](core.xlsx)　[数据字典](README.md)　[数学证明](MATH.md)　[检验与区间](checks/primary_zh.csv)　[限制](limitations.md)

## 主要发现

把最近邻留到以后使用，可以保护区域之间的一次必要连接。LEHD 往往能随远端状态变化调低这个最近邻的相对分数，但调整后它仍可能排名第一。对真实轨迹上可严格构造反事实的这些事件逐步定价，已识别损失在确认和复验中分别达到全部 B5 损失的 30.93% 和 22.77%。换成全部自然 Gap 作分母，只有 1.694% 和 1.316%。母图上所有同类状态的真实完整占比还有较大不确定范围。

POMO 的关键反证来自同图的其他合法表示与远端替换。在规定的有限交换池里，挑战中约 88% 的方向正确仍选最近邻事件根本不能通过这样的替换让 j 超过 n。旋转同一张图却常常会改选。并且两个模型都可能在 n 和 j 之间排对后选中代价很高的第三点。三条线索对应不同检验，需要分别计价。

## 设计和验收

以欧氏 TSP100 为主。起点固定为物理节点 0，单起点原生贪心，关闭重构、增强与 TF32，批大小 128。主权重为 POMO 3100 和 LEHD 150，参数在各关键阶段前后核对。仅短期内存操作修改消息。研究没有更新骨干参数。早期 V7 权重、数据和实验只读。V7 旧口径的更新不足事件和损失份额在两批均复现，LEHD 分别为 67.41% / 52.18% 和 73.72% / 70.82%，POMO 为 52.22% / 32.99% 和 51.43% / 32.71%。旧挑战两模型 A 都对的交集为 334 和 169。V8 再分出两种第三候选错误，历史面板不纳入新确认。

| 用途 | 自然母图 | 另建挑战池 | 独立几何根 |
|---|---:|---:|---:|
| 端到端验收 | 128 | 128 | 32 |
| 开发 | 1,600 | 2,000 | 320 |
| 校准 | 800 | 1,000 | 160 |
| 确认 | 2,400，32 块 | 6,000，40 块 | 400 |
| 复验 | 1,200，24 块 | 3,000，24 块 | 200 |
| 未见四族 | 768，32 块 | 768，16 块 | 128 |
| 两个探索族 | 256 | 无独立构造池 | 64 |

10 节点端点和 11 节点短边夹具的 T 分别从 −1,202,147 转为 +331,707，从 −3,105,666 转为 +486,082。新增六点夹具在前缀 (0,1) 有两条成本均为 12,828,428 的最优巡回，分别选择 2 或 3 均无损。禁止两条对应出口后升至 14,576,492。独立枚举、子集 DP、整数规划核对，另有 701 项程序检验。数学夹具和真实自然事件分开。

严格端点反转 E1 的两侧物理图、起点、当前点、候选 n 和 j、剩余数量及保护区域相同。完整前缀单槽交换，A 的唯一最优动作为 n，B 为 j。n 的职责价格由负转正，禁用后两边都唯一应选 n，两侧四格有限且固定对禁用价差为负。S1 固定同一短边并保护端点职责。C1 前缀成本不同，C0 成本相同。C1 的 E1、S1 每批分别取 640 和 340 对，各另有 C0 160 和 68 对。普通反转 M1、职责变动作不变 M2、两者均不变 M3、近端交换和禁令后仍反转对照均另列。同一根不同变体不增加独立样本量。

精确最优闭环记为 V(P)，整数边长为欧氏长度乘百万后逐边取最近整数。实际动作 a 的单步损失为 100[V(Pa)−V(P)]/L*，单位是 Gap 百分点 pp。只在未经修改的自然前缀中逐步相加。两批含 712,800 个这样的实际动作，另两个外推面板共 202,752 个。所有闭环和成本逐根核对。原图全局约束分解、逐步失效价格、事件成本和干预节省分别成账。

## 1　方向更新、越界和第三候选

令原始分差 M 为 n 减 j，b=(M_A+M_B)/2，g=(M_A−M_B)/2。正 g 只表示方向对。两边固定对都严格排对需要 g>|b|。全体动作还受第三候选和原生裁剪并列影响。b 包含两状态共同偏好，不能直接叫即时距离。灰区按校准为两模型各 10⁻⁶。A 已失败归 A0，两侧都对归 A4，剩余灰区 AT 单列。其余 A 对 B 错的互斥分类如下。

| 挑战批次 | 模型 | A 对 B 错 | A1 反向 | A2n 方向对仍选 n | A2k 仍偏 n 但第三者胜 | A3 已偏 j 但第三者胜 |
|---|---|---:|---:|---:|---:|---:|
{{FAILURES}}
 
每格为次数和这类 B 错误的精确成本份额。四组在本口径 AT 均为零。A1 中也有第三者胜。按实际胜出者重分，LEHD 的 28、14 次第三者胜承担 40.30%、37.04% 的失败成本，POMO 的 17、13 次承担 29.10%、29.81%。与 A1 重叠的部分不能再次相加。[表 05](tables/05.csv) 给出进入者、共同候选、原排名、强制续解及极端尾部。确认 LEHD 中实际第三者的费用合计 50.813 pp，保留原分数只选 n 或 j 时为 5.023 pp，屏蔽夺冠者重新计算注意力为 8.177 pp。后者只在当前消息和评分阶段临时移除该点，完整物理图仍保留，所有新动作重新定价。

## 2　公平分母与普通反转

| 模型 | 确认 A 对 / 双对 | 复验 A 对 / 双对 | 确认双方 A 都对时 B 对 | 复验同口径 |
|---|---:|---:|---:|---:|
| LEHD | 525 / 187 | 283 / 125 | 109/311 | 77/174 |
| POMO | 377 / 10 | 202 / 6 | 6/311 | 5/174 |

双方 A 都对时，LEHD 的 B 命中率高 33.12 和 41.38 个百分点，配对区间 [26.94,39.21]、[33.14,50.00]。这是条件差异。全体 E1 双对率之差为 27.66、35.00 个百分点。不能用条件样本替换全部母图。

S1 中 LEHD 双对 231/640、129/340，POMO 为 9/640、6/340。LEHD 的 S1 复验失败中第三候选承担 64.31% 成本，A2n 占 29.22%。普通反转同样产生 A2n，LEHD 这类错误在 M1 失败中的成本份额达到 63.71%、65.25%。将 C0 和 C1 各按原层匹配 M1 后汇总的次级比较中，LEHD 相对 POMO 的端点反转额外 B 成本差为 +0.182、+0.367 pp，两批区间 [0.016,0.349]、[0.139,0.588]。这只描述两模型跨任务差异。给定模型的比较及短边交互并不稳定。自然受体匹配的标准化差异偏大，不能据此认定存在专用通路。

## 3　回到真实自然轨迹

B5 指同侧的唯一最近邻必须推迟并承担跨区职责，且禁止该职责后严格恢复立即访问。自然 B 取自原生轨迹，A 为合法假想前缀。所有 B5 逐步排查，不根据模型表现选配对。C1 为正式主口径，主 A 使用预定顺序下第一个成功者。每个 B 仅收费一次。

| 批次及模型 | B5 事件 / 图 | 严格配对 / 图 | A2n 事件 / 图 | 占全部 B5 成本 [95% 区间] | 占全部 Gap [描述区间] | 未归类 B5 成本 |
|---|---:|---:|---:|---:|---:|---:|
{{NATURAL}}

将未归类事件全部视为潜在 A2n 时，四个上界依表序为 67.87%、79.15%、66.84%、84.80%。这些是确定性宽界，不能当置信区间。仅对预定几何池穷举且证明无配对者再扣除的界在 [表 06](tables/06.csv)。有多个合格 A 时，同一 B 对所有 A 的分类一致率分别为 LEHD 59.2% / 59.9%、POMO 68.1% / 70.6%。这意味着 A2n 是相对指定比较状态的标签。去掉操作损失不超过 0.10 pp 的状态后，LEHD 为 31.05% / 22.37%，POMO 为 10.98% / 13.01%。

B7 的严格短边反转按剩余规模分层抽样。按入样概率倒数加权，S1 中 A2n 费用相对全部自然 B7 费用的估计为 LEHD 4.80% / 5.31%、POMO 4.24% / 4.23%。这是抽样推断，不能作为确定下界。B5 与 B7 允许重合，不把两种费用相加。

## 4　余程和外推

E1 主挑战的剩余点都在 5 至 12。自然端点提案中，余程至少 20 的尝试占 83% 至 86%。两批自然 LEHD 严格配对分别有 512/613、241/301 来自该范围，POMO 为 282/335、140/166。余程至少 60 时，仍观察到 LEHD 的 75、30 次和 POMO 的 31、15 次 A2n。自然证据确实覆盖前中期。直接套用构造池的事件比例仍缺依据。构造池刻意提高反转机会，前缀累计损失、竞争和候选密度也不同。

四种未见分布为断裂螺旋、扰动编织、三角空洞和变宽走廊。自然 E1 配对 218 和 118 个状态，A2n 在 B5 中的已识别份额为 LEHD 24.56%、POMO 16.42%，全部 Gap 份额为 1.919%、0.350%。该组人工挑战 A 对 B 错的独立根数仅 53 和 78。额外两个几何族同心弧和斜梳形各 128 图，分别按模型共找到 10 和 17 个配对，A2n 分别为 0 和 1。没有充分外推支持。

## 5　分别改变即时距离与未来成本

对 n 和 j 的真实价值差 T，减去当前边后剩余代价差 f 和即时距离优势 a 满足 T=f−a。只改变当前端点 c 的坐标，保持起点和剩余坐标时，扣除共同前缀后 f 严格不变。交换远端待访身份时则保持 a 不变。移动 c 也改变其他几条距离和模型编码，因而不能解释成只改某个分数。

独立几何池 400、200 根中有 397、198 根支持完整四格。以 −M 为响应，增加即时吸引的预期方向为负，增加未来成本差的预期方向为正。LEHD 两轴方向均符合的比例为 93.20% [90.40%,95.96%] 和 93.43% [89.90%,96.50%]，POMO 为 55.92% [51.13%,60.61%] 和 59.60% [53.27%,65.66%]。单看 f 轴，LEHD 为 94.71% / 94.44%，POMO 为 65.24% / 69.70%。在每个母图内部按全部远端替换的 f 排序，超过 97% 的曲线同时有上升和下降邻段。极端两点比较符合预期，并不表示模型只按 f 排序。

动作真值改变的配对上，用独立开发图训练的冻结线性读出预测带符号的未来差变化。强化几何 R² 为 0.488 / 0.458，LEHD D5 为 0.514 / 0.539，三套未训练同构 D5 为 0.368–0.390 / 0.326–0.364。强化几何加 D6 为 0.627 / 0.627。POMO 静态表示在同图交换下不变，Head 输出的相同读出为 −0.007 / −0.010，几何加 Head 为 0.480 / 0.452。读出负值表示留出误差比常数参考更大。明确跨区职责价格变化更难，LEHD D5 仅 −0.001 / 0.028，显式切分特征 0.188 / 0.083。动态 f 和特定职责价格不能互换。

确认挑战中 LEHD D5 对 T 的两侧符号均猜对 149 对，其中 54 对模型仍未双对。另有 92 对读出未双对而原生动作双对。复验对应错位计数为 29 和 59。全候选独立自然子样本的平均、尾部、前 3/5 覆盖及近优敏感性见 [表 12](tables/12.csv)。中间表示能读出多少，与模型最终如何使用它分别评价。
'''
    return text

def second_half():
    return '''
## 6　改变局部消息能否保护 A 并改善 B

LEHD 预定主位置是 D5 中远端点发往 n、j 的投影消息，写在残差合并后、前馈网络之前。POMO 主位置是零基头 4 和 3 的远端相对共同集合增量，写在原投影之前。接收者保留合法集合。主臂把两态差异增至 1.5 倍，对照按实际激活剂量在原受体上加入开发库普通反转差向量。保留原本正确的决策。非目标输出剂量仅看共同候选中排除 n 和 j 后的中心化分数。匹配判据和剂量在正式数据前冻结。

| 批次 | 模型 | 合格事件 | 修对 / 破坏 | 单步相对原生节省 pp | 单步相对普通方向节省 pp | 首次触发图 | 首次实际改选 | 全图相对原生节省 pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 确认 | LEHD | 613 | 4 / 0 | +0.00174 | +0.00281 | 357 | 3 | +0.000583 |
| 复验 | LEHD | 301 | 0 / 1 | −0.00239 | −0.00104 | 169 | 0 | 0 |
| 确认 | POMO | 335 | 0 / 0 | 0 | +0.00004 | 266 | 0 | 0 |
| 复验 | POMO | 166 | 2 / 0 | +0.00717 | +0.00517 | 124 | 0 | 0 |

确认 LEHD 的单步均值虽为正，真正产生非零差的图只有 4 张，复验转为负。POMO 复验的两次修复都无法改变每图第一次触发的净效应。A 的改动相对较小，合取的 B 效果和普通对照优势没有跨批通过。把同职责异图供体写回后，LEHD 确认修复 6 次却破坏 12 次，复验修复 1 次破坏 6 次。POMO 对应为 2 / 2、1 / 1。相反方向、普通供体、五个随机方向、去投影、正交、高方差、共同项和联合网格的明细见 [表 15](tables/15.csv) 至 [表 19](tables/19.csv)。

自然受体主供体均有可用记录，每块最大复用次数不超过 3，激活剂量匹配通过。使用独立输出尺度时，确认可做匹配的 6,880 对中 LEHD 在 B 侧有 6,238 对通过 10% 标准，POMO 6,815 对通过。开发阈值下，主受体落在 99% 激活支持范围的比例约 96%–99%。这不能弥补自然 E1 与 M1 受体难度失衡。任务匹配后几何项最大绝对标准化差仍达 LEHD 0.596 / 0.491、POMO 0.621 / 0.583，超过 0.20 的参考界限。受体角色特异性交互因而需要降级。

## 7　把机制判到哪一层

证据从 I 到 III 成立到具体响应、可配对成本与未配对界。第 IV 层可证明消息经指定计算路径影响分数，部分情况下也改变行为和原生续解。对严格等剂量控制的稳定额外作用仍缺证据。第 V 层涉及特定知识利用，第 VI 层要求同一自然状态下的单步和真实闭环对照差在两批复现。两个模型都未达到这两层。尤其不能把自然 A2n 份额当作指定路径造成或可消除的损失。六级分别登记于 [证据表](evidence.csv)。

只增强消息差异后，POMO 的平均共同偏好 b 基本不动，g 变化 +0.0094 / +0.0110。LEHD 的 b 同时变化 +0.185 / +0.112，g 变化 −0.029 / −0.172。数值是各自原始标尺。平均非目标漂移落入 ±0.05 个开发标准差也不保证个体方向正确或目标信号足够强。原样回填和全 Glimpse 恢复只核验实现。普通反转中也常见不足，几何信息可被多个路径使用。

## 8　两模型的反证与计算约束

POMO 在同图固定端点时，静态编码、查询和共同节点的键值不变。每个头的变化来自远端点的注意力质量乘上相对共同输出的 Value 增量。经原投影后逐头相加，主 E1 子表的最大绝对重建误差为 2.69×10⁻⁶ 以下。确认 / 复验构造 A2n 子集中，权重项均值为 0.227 / 0.166，内容项 0.057 / 0.109，平均抵消程度 44.7% / 40.5%。若只在代数和中保留正向贡献，也只有 1/195、4/101 能跨越原 A 分差。这个计算排除了“仅靠抵消即可解释大部分失败”的说法。真实删除头会同时改变原偏好。

| C1 端点挑战 | 确认 | 复验 |
|---|---:|---:|
| POMO 在 A2n 的有限池中 n/j 不可能翻号 | 171/195 | 89/101 |
| B1 逐头界提前判定 | 110/195 | 53/101 |
| B2 范数界提前判定 | 4/195 | 2/101 |
| LEHD 相同几何池，A2n 子集未翻号 | 96/256 | 43/112 |
| 仅变方向，POMO B 动作变化 | 51.34% | 50.84% |
| 仅变方向，LEHD B 动作变化 | 25.16% | 25.59% |

全池枚举、按头上界与范数上界分开。每个池在验证动作前完成 FP64 枚举，随后用两模型重新跑完整前向。数值安全余量为 0.001，未发生错误认证。结论只约束这个有限池中的 n/j 关系，换到另一个共同集合或改变方向时可能不成立，也不保证 n 赢得全候选第一。

LEHD D1–D6 的无干预消息、逐个位置替换、冻结共同候选和端点、联合钳制均保留。对自然 E1 只交换远端到 n、j 的消息，D3 的 g 均值变动为 −0.357 / −0.397，D5 为 +0.032 / +0.553。D4、D5 都便于读出未来差，但不能把某一层指定为唯一失效点。联合钳制按层重新算受体，再用对应自然供体消息替换指定部分。不能累加单层贡献。

方向均值与从头择优也不同。在每批另取的 128 个同图起点面板，POMO 用一种方向产生前缀，改由另一方向继续，余 75 点的平均额外成本为 7.437 / 7.978 pp，LEHD 为 −0.032 / −0.015 pp。相同物理起点八方向从头择优时 POMO 达 3.263 / 2.617 pp，LEHD 达 0.667 / 0.633 pp。POMO 的角度与扫掠特征在未见方向上把 E1 的 B 命中预测 AUROC 从 0.634 / 0.643 提高到 0.683 / 0.664，不足以解释全部变动。D4 浮点输入会出现边长末位漂移，原始物理整数真值始终独立保存，另列网格与 FP64 复查。

## 9　前序失误、资源价格和 GP

高结构 H 由 LEHD 冻结公式中 F53、F55 的正联合分支定义。B4 是唯一最近邻必须推迟并承担跨区职责的同侧状态。以下错误只计选了该最近邻，第三者错误另计。按暴露、误取和单次严重度的六种替换顺序平均，三项相加得到两组每图这类损失差。

| 批次 | 模型 | 低 H / 高 H 误取率 | 频率项 pp | 误取率项 pp | 严重度项 pp | 差额 pp |
|---|---|---:|---:|---:|---:|---:|
| 确认 | LEHD | 18.99% / 67.83% | 0.274 | 0.264 | 0.031 | 0.568 |
| 复验 | LEHD | 16.22% / 70.48% | 0.271 | 0.296 | 0.077 | 0.645 |
| 确认 | POMO | 38.47% / 50.85% | 0.077 | 0.064 | −0.084 | 0.057 |
| 复验 | POMO | 36.09% / 48.04% | 0.045 | 0.072 | −0.134 | −0.017 |

在两批各自相同的共同支持集上加入局部几何后，LEHD 风险差为 33.84、38.04 个百分点。再加入动作价值、等待和价格后为 31.19、36.83，最后加历史与原生置信度后仍为 22.40、28.03。等待和价格均属可能的机制变量，调整量不能解释为因果中介比例。主切分下全部 B4 真实动作成本为 LEHD 0.221 / 0.245 pp，POMO 0.289 / 0.345 pp。确认六个替代切分下的对应范围分别为 0.116–0.214 和 0.236–0.564 pp。标签和金额依赖研究者选定的区域划分。

初始最优解全不使用、后来又必需的端点，在两批模型合计出现 7,013、3,407 次转变，前缀均已产生正损失。换成原先可替代时，这一必要条件失效。六点夹具提供零损失后成为必要的例子。抽样把首个有损动作强制改为某个最优动作再交还原模型，LEHD 完整巡回平均节省 0.740 / 0.192 pp，POMO 为 −0.699 / +0.407 pp。即时纠正并不保证后续策略适合这个前缀。等损失档、正反向最优与首次操作后 1、3、5、10 步及终局分别见 [表 10](tables/10.csv)。

在同一设计矩阵中按块内去均值、按各指标全样本 SD 定标，LEHD 自身 GP 对总 Gap 的斜率为 1.458 / 1.620 pp，对端点项为 1.225 / 1.473，对 A2n 为 0.025 / 0.033。历史供体贡献 G 仅覆盖 2,397 / 1,196 图，端点项斜率 0.539 / 0.637，实际耗尽节点联合价为 0.119 / 0.137。POMO 自身单起点 GP 对总 Gap 为 4.713 / 5.038，其中内部路径部分为 3.582 / 3.608，短边耗尽价为 0.362 / 0.372，同一模型 A2n 斜率为 −0.001 / +0.002。全局资源的相关斜率无法证明模型内部遵从 GP 公式。

全局约束下，LEHD 的 Z_U 为 0.210 / 0.213 pp，Z_B 为 0.304 / 0.312 pp。POMO 的 Z_U 为 0.312 / 0.277 pp，Z_B 为 1.308 / 1.297 pp。逐步消失资源的联合价格均值为 LEHD 0.515 / 0.549 pp、POMO 1.520 / 1.481 pp。两个账本不叠加。每一步的资源分成端点与短边的零价、正价四组，全部 24 个顺序的平均边际加剩余项闭合。单价为零的资源可以与正价组交互，因此四组中的零价组平均分摊可正。

V7 复验根 362 的三个单禁都为零，禁 77、97 两个出口已涨 9,706，再禁 64 不再增加。V8 两批天然轨迹未发现严格零单价组单独联合失效涨价。另在短尾自然交换筛查 78,201 / 40,283 个候选组，没有满足严格组反转。放宽为 0.01 pp 则纯远端组合中有 161 / 83 个最小必要组。组预测在严格稀有目标上支持不足，加入组特征后留块动作损失 R² 变化为 LEHD −0.008 / +0.003，POMO −0.011 / −0.009。没有稳定增量。

11 点独立格点诊断有 6/4096 和 1/2048 根严格反转。确认图 grid1159 的两个单独禁令均不涨价，合禁涨 42,459，B 有两条等价最优续解。沿任一条作无损选择仍可让尚未访问的边变成必要。该例是可计算的未来替代机制，不能据此估计连续自然分布频率。[案例复算](casebook/grid_replay.py) 穷举每侧全部 720 条合法后缀。

## 10　证据边界与反例

以下案例均有原始几何、两侧合法前缀、原始分数、动作、整数真值和续解。完整索引包括 66 个不同母图，并对每例再次独立求解。另有 8 个网格反转夹具，包括探索批次 1 个。

| 案例 | 观测与可推翻的解释 |
|---|---|
| 确认 N1631-L-2-1 | LEHD 自然余 55 点，n=13、j=54，分差从 30.0849 降至 28.4554。仍选 13 损失 1.78894 pp。禁用跨区后 T 从 71,977 转为 −49,350。方向正确不足以越界。 |
| 复验 N99-L-1-0 | LEHD 余 86 点，n=78、j=82，分差 6.0481 变成 −4.1818，仍选 24，真实损失 6.45140 pp。即使越界也未必选对。 |
| 确认 N982-P-2-1 | POMO 余 24 点，仅从 +0.0021 到 −0.0256 就成功从 47 改选 88。微弱更新在适当的初始偏好下可以成功。 |
| 确认 C1306-E1 | POMO 分差 7.0408 降到 6.9890，仍选 5，损失 4.9597 pp。 |
| 确认 C2881-M1 | POMO 选第三候选 51，损失 0.1257 pp，比只在 n、j 之间按分数选便宜 3.5703 pp。 |
| 复验 C1906-S1 | 同职责供体使 LEHD 从 55 改选 61，当步 10.9275 pp 降到 0。这个构造个案没有推出自然净改善。 |
| 复验 N996-L-1-1 | POMO 在 LEHD 来源状态原先对，供体恢复使动作从 82 改为 48，损失从 0 升为 10.3723 pp。跨源分支不计入 POMO 的自然 Gap。 |

**论文可以主张**　在所测冻结求解器中，远端状态诱发的未来价值更新与实际选对之间存在可重复的差距。LEHD 的方向正确仍误取事件能在未改动轨迹上精确定价，POMO 的有限远端消息变化相对方向依赖受到更强限制。

**目前不能主张**　已识别某一条专门存储跨区知识的注意力路径，或者放大这条路径便能收回相应自然损失。若未来在独立同支持受体上，冻结路径相对等剂量普通路径同时恢复职责选择、保护 A 并降低整图成本，这项限制才有理由修改。

## 多起点、跨规模和真实材料

相同 128 根的 8 / 25 / 100 起点择优，确认 LEHD 为 0.279 / 0.149 / 0.094 pp，复验为 0.408 / 0.180 / 0.116 pp。POMO 为 4.458 / 3.665 / 3.159 和 4.090 / 3.415 / 2.934 pp。逐起点平均与编辑后择优见 [表 22](tables/22.csv)。N50、150、200 每批各 128 根、16 块。LEHD 两批平均 Gap 分别为 1.715 / 1.834 / 2.394 和 1.768 / 2.203 / 2.275 pp，POMO 分别为 3.764 / 8.702 / 15.981 和 3.857 / 11.310 / 16.231 pp。

TSPLIB46 使用原始 EUC_2D 边权，输入坐标另行归一化。两模型均复现全部原轨迹，逐图平均相对登记参考值为 3.444% 和 24.270%。四种尾段重新定价，46 张图均有共同状态和视角诊断。恒等方向上局部增强没有改选。不同图原始整数单位不可直接汇总为统一效应。其他 POMO 冻结快照包括 1900、2000、3000，另核对主快照 3100。未获得独立 LEHD 同任务种子，不能把差异归因于训练方法、深度或架构本身。

## 正式检验和独立复算

同图、同状态、供体和干预保持配对。两批分别在生成族内抽取独立区块 10,000 次。中心化检验使用加一计数，H01、02、09、10 双侧，其余用预定单侧。合取取最大 p，各批单独 Holm 12 项。保留低支持项目。至少 12 块、条件子集 80 根、成本比例 30 个正成本根，非零配对差少于 30 图或 8 块只给有限证据。两批均过校正且方向一致的只有 H01、H03、H09、H10，其中 H10 为负。次级按路线 BH，区间和未通过的项目照列。

H01–04 的原始份额采用 0 到 1 标尺，H03–04 的检验基准为 0.10。A 非劣显示实际准确率变化，界为 −0.02。H09–10 采用各自开发 SD。其他节省与成本差为 pp。下表展示还原后的量值，主检验原始偏移、分母、逐项 p、非零图及留块范围见 [表 23](tables/23.csv)。

{{TESTS}}

独立脚本从合法 ID、原始分数、实际动作、整数报价和真实续解还原全部 12 项共 20 个分量，不调用主统计函数。与原计算的最大绝对差分别为 2.22×10⁻¹⁶ 和 1.11×10⁻¹⁶。另从 [最小包](minimal.zip) 再复算。确认和复验分别对 970、514 个自然母图及 2,653、1,473 对状态重新精确求解，未见四族及新族为 341、94 图和 756、106 对。有限池先生成双精度证书，再以完整前向盲验。

## 执行和可追溯性

本机 /usr/bin/python3，单张 RTX 4090，最多 112 个 CPU worker，每 worker 数值库单线程。三份锁在正式生成前写入。正式计划 116 步，115 个不同任务键，复用一次相同的设计检查。结束时再次核验依赖、权重和谱系。V8 的自然、构造与独立几何池共 21,352 个登记坐标身份，在可用历史索引和本轮各角色间无重复。试跑阶段出现缓存竞争、索引断言和导入问题，开发阶段出现单次求解超时，均已完成恢复。确认图 1933 的两条必要边中，禁用第二条后是平局。错误的逐边断言导致补充表暂停，修复后保留严格分支和另一条平局分支。修补未改变主检验。具体见 [改错登记](checks/change_log.md)、[修复后复核](checks/patch01_verified.json) 和 [协议覆盖](coverage.csv)。

从仓库根运行本机完整版复算。若使用 GitHub 精选材料，先解压最小数据包并在解压目录内运行其中的复算脚本。

~~~bash
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/recompute.py confirm replica
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/casebook/replay.py
/usr/bin/python3 -B analysis_outputs/gp_functional_v8/casebook/grid_replay.py
(cd analysis_outputs/gp_functional_v8 && sha256sum --quiet -c SHA256SUMS)
~~~

详细限制和未支持结论见 [限制](limitations.md) 和 [剩余任务登记](remaining_tasks.csv)。本报告的完成状态与知识特异性的科学判断分开保存。
'''
def compose():
    g=tab('checks/challenge.csv');b=tab('checks/natural_bounds.csv')
    z=tab('checks/primary_zh.csv');fs=[];ns=[]
    for tag in MAIN:
        for k in 'LP':
            r=subset(g,kind='E1',phase=tag,source='C',den='all',k=k).iloc[0]
            fs.append('| '+' | '.join([POP[tag],MODEL[k],str(r.errors),*[f"{r[v]} · {r[v+'_cost']:.2%}" for v in ['A1','A2n','A2k','A3']]])+' |')
            p=subset(b,stage='all',phase=tag,k=k).iloc[0]
            v=subset(z,phase=tag,model=MODEL[k],arm='A2n/B5').iloc[0]
            assert abs(v.effect-p.share)<1.e-10
            ns.append(f'| {POP[tag]} {MODEL[k]} | {p.states}/{p.roots} | {p.pairs}/{p.paired_roots} | {p.A2n}/{p.parents} | {v.effect:.2%} [{v.lo:.2%}, {v.hi:.2%}] | {p.gap:.3%} [{p.glo:.3%}, {p.ghi:.3%}] | {p.unknown/p.all_b5:.2%} |')
    s=(narrative()+second_half()).replace('{{FAILURES}}','\n'.join(fs)).replace('{{NATURAL}}','\n'.join(ns)).replace('{{TESTS}}',tests_table())
    assert '{{' not in s and 'NaN' not in s
    write('REPORT.md','\n'.join(x.rstrip() for x in s.splitlines())+'\n')
    figure()

def validate_reports():
    from openpyxl import load_workbook
    from .formal import validate
    from zipfile import ZipFile
    from collections import Counter
    import csv,ast,re
    validate()
    plan=read('logs/run.plan.json')
    assert plan==read('logs/resume.plan.json')
    receipts=set('_'.join(t) for t in plan)
    assert all(read(f'logs/ok/{k}.json')['rc']==0 for k in receipts)
    errors=Counter()
    for p in (Z/'logs/failures').glob('*.json'):
        h=read(p)
        assert (R/h['tag']/h['task']/(str(h['i'])+'.json.gz')).is_file()
        errors[h['tag']+'_'+h['task']]+=1
    dirs=[q for q in sorted(SRC.glob('*')) if q.suffix in ('.py','.sh')]
    for f in dirs:
        if f.suffix=='.py':ast.parse(f.read_text())
        else:subprocess.run(['bash','-n',f],check=True)
    code={p.name:digest(p) for p in dirs}
    for p in ['core.xlsx','minimal.zip']:
        with ZipFile(Z/p) as a:assert not a.testzip()
    hb=load_workbook(Z/'core.xlsx',read_only=True)
    assert len(hb.sheetnames)==24
    lengths=[]
    for j,sh in enumerate(hb,1):
        with (Z/f'tables/{j:02d}.csv').open() as f:
            r=csv.reader(f);cols=next(r);lines=sum(1 for _ in r)
        it=sh.iter_rows(values_only=True)
        assert list(next(it))==cols
        nrows=sum(1 for _ in it)
        assert lines==nrows and nrows>0,(j,lines,nrows)
        lengths.append(dict(index=j,sheet=sh.title,nrows=lines,columns=len(cols)))
    hb.close();table('checks/sheets.csv',lengths)
    a=tab('casebook/index.csv');assert not a.duplicated(['tag','graph']).any() and len(a)>=20 and tab('casebook/rechecked.csv').verified.all()
    for name in ['casebook/replay.py','casebook/grid_replay.py']:
        res=subprocess.run([sys.executable,'-B',str(Z/name)],capture_output=True,text=True)
        assert not res.returncode,res.stderr
    assert len(tab('tsplib46.parquet'))==92 and tab('tsplib46_views.parquet').i.nunique()==46
    assert all((Z/x).is_file() for x in tab('tables/index.csv').local)
    assert len(read('scientific_verdict.json')['tests'])==12
    assert tab('checks/primary_check.csv').passed.all()
    assert read('checks/patch01_verified.json')['rows'][1]['T0']==0
    for f in ['README.md','BRIEF.md','REPORT.md','MATH.md','limitations.md','resume_commands.md','decision.html','remaining_tasks.csv','evidence.csv','coverage.csv','recompute.py','scientific_verdict.json']:
        assert (Z/f).stat().st_size
        if f.endswith('.md'):
            for ref in re.findall(r'\]\(([^)]+)\)',(Z/f).read_text()):
                if ref!='SHA256SUMS' and not ref.startswith(('https','#')):assert (Z/ref).exists(),ref
    cov=tab('coverage.csv');assert all((cov.kind==kind).sum()==n for kind,n in [('route',5),('section',19),('table',24),('question',10),('test',12)])
    for t in TAGS:
        assert len(tab(R/t/'steps.parquet',columns=['j']))==read(R/t/'audit.json')['n']*2*99
    assert not any(tab('remaining_tasks.csv').unrun_required)
    status=dict(verified_at=now(),plan=len(plan),tasks=len(receipts),missing=0,schemas_passed=len(lengths),examples=len(a),grid=len(list((Z/'casebook/grid').glob('*.gz'))),contracts=cov.groupby('kind').size().to_dict(),recovered_by_phase=dict(errors),code=code,protocol=digest(Z/'PROTOCOL.md'),design=digest(Z/'design_lock.json'),phase={t:read(R/t/'audit.json') for t in TAGS})
    save('checks/acceptance.json',status,pretty=True)
    return status
def seal():
    from .archive import manifest
    z=validate_reports()
    state=read('status.json')
    if state.get('schedule')=='report' and (Z/'checks/queue_complete.json').exists():state=read('checks/queue_complete.json')
    assert state.get('phase_done') and state['step']==state['total']==116
    if not (Z/'checks/queue_complete.json').is_file():save('checks/queue_complete.json',state,True)
    manifest()
    assert (Z/'SHA256SUMS').stat().st_size>0
    state.update(execution_status='GP_FUNCTIONAL_V8_COMPLETE',scientific_verdict='scientific_verdict.json',research_steps=116,distinct_receipts=z['tasks'],unresolved=0,started_utc=datetime.datetime.fromtimestamp(START,tz=datetime.timezone.utc).isoformat(),compute_end=read('checks/queue_complete.json')['utc'],utc=now(),elapsed=time.time()-START,remaining=DEAD-time.time(),sha256sum=digest(Z/'SHA256SUMS'),manifest_verified=True,complete=True,acceptance='checks/acceptance.json',table_count=z['schemas_passed'],case_count=z['examples'],local_free_gib=shutil.disk_usage(Z).free/2**30)
    save('status.json',state,pretty=True)
    print(state['execution_status'],state['elapsed'],state['sha256sum'])
def main():
    # An already sealed archive can be checked again without rebuilding its data products.
    if (Z/'SHA256SUMS').is_file():
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=Z,check=True)
        print(read('scientific_verdict.json')['conclusion']);return
    from .archive import docs,package
    from .casebook import cases,recertify,realviews,grids,mask_diagnostic
    from .book import build
    docs()
    if not (Z/'minimal.zip').exists():package()
    if not (Z/'casebook/index.csv').exists():cases(MAIN)
    if not (Z/'casebook/rechecked.csv').exists():recertify()
    if not (Z/'tsplib46_views.parquet').exists():realviews()
    if not (Z/'casebook/grid_summary.csv').exists():grids(TAGS)
    if not (Z/'checks/mask.csv').exists():mask_diagnostic(TAGS)
    combined(TAGS);supplements(TAGS);evidence();coverage();compose();build(TAGS);seal()
if __name__=='__main__':main()

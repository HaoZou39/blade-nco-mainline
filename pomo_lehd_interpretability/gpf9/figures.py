"""Plots for the holdouts and actual eight-candidate case witnesses."""
from .base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

C={'P':'#2465a5','L':'#c4552b','ink':'#142d43','a':'#00746e','b':'#7f50a3'}
FN=dict(zip(FAMILIES,['均匀','聚类','各向异性','混合']))
PH={'confirm9':'确认','replica9':'复验','dev9':'开发'}
def theme():
    plt.rcParams.update({'font.family':['Noto Sans CJK SC','DejaVu Sans'],'font.size':10,
        'axes.edgecolor':'#b4c2cb','axes.spines.right':False,'axes.spines.top':False,
        'axes.labelcolor':C['ink'],'text.color':C['ink'],'axes.titlecolor':C['ink'],
        'xtick.color':'#455968','ytick.color':'#455968','axes.unicode_minus':False,
        'axes.titleweight':'bold','axes.titlelocation':'left','figure.dpi':110,
        'savefig.dpi':160,'axes.axisbelow':True,'legend.frameon':False})
def finish(fig,path):
    for ext in ['.png','.pdf']:
        b=io.BytesIO()
        fig.savefig(b,format=ext[1:],bbox_inches='tight',facecolor='white')
        write(path+ext,b.getvalue())
    plt.close(fig)

def distributions(q):
    fig,ax=plt.subplots(2,2,figsize=(12,6.2),sharex=True,layout='constrained')
    limit=np.max(abs(q.D))
    for i,k in enumerate('PL'):
        for j,phase in enumerate(TEST):
            a=ax[i,j]
            for z,f in enumerate(FAMILIES):
                d=q[(q.phase==phase)&(q.k==k)&(q.family==f)].D.to_numpy()
                y=3-z
                a.scatter(d,y+rng('display',phase,k,f).uniform(-.19,.19,len(d)),s=9,color=C[k],alpha=.36,linewidths=0)
                lo,mid,hi=np.quantile(d,[.1,.5,.9])
                a.plot([lo,hi],[y,y],lw=2.2,color=C['ink'])
                a.scatter([mid],[y],marker='|',s=110,color=C['ink'])
            a.axvspan(-.05,.05,color='#cfdae2',alpha=.5)
            a.axvline(0,color=C['ink'],lw=.75)
            a.set_yticks(range(4),[FN[f] for f in FAMILIES[::-1]])
            a.set_xscale('symlog',linthresh=.1,linscale=.7)
            ticks=[-10,-3,-1,-.3,-.1,0,.1,.3,1,3]
            a.set_xticks(ticks,labels=[str(t) for t in ticks])
            a.set_xlim(-limit*1.08,3.1)
            a.set_title(f'{LABELS[k]}  ·  {PH[phase]}')
            a.grid(axis='x',color='#e0e6ea',lw=.7)
    fig.suptitle('同族图的策略分差分布    |    线段为第 10 至 90 百分位，竖线为中位数',fontsize=14,fontweight='bold')
    fig.supxlabel('←  多视图 B 更优           D（%，±0.1 内线性，外侧对数）          多起点 A 更优  →',fontsize=11)
    finish(fig,'figures/distribution')
    # Additional readable central region without excluding observations in the main figure.
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for a,k in zip(ax,'PL'):
        for j,phase in enumerate(TEST):
            sub=q[(q.phase==phase)&(q.k==k)]
            for z,f in enumerate(FAMILIES):
                y=np.sort(sub[sub.family==f].D)
                a.step(y,np.arange(1,len(y)+1)/len(y),where='post',linestyle=['-','--'][j],
                       color=['#126885','#c25f40','#805991','#4f8553'][z],label=FN[f] if not j else None)
        a.axvspan(-.05,.05,color='#a7bac8',alpha=.24)
        a.set_title(LABELS[k])
        a.set_xlabel('D（%）')
        a.set_ylabel('累积比例')
        a.grid(alpha=.25)
    ax[0].legend(loc='upper left')
    fig.suptitle('分布细节    |    实线为确认，虚线为复验',fontweight='bold')
    finish(fig,'figures/cdf')

def calibration(q):
    fig,ax=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    rows=[]
    for i,k in enumerate('PL'):
        w=q[q.k==k]
        limit=[min(w.D.min(),w.pred_GP.min(),0),max(w.D.max(),w.pred_GP.max(),0)]
        pad=.04*(limit[1]-limit[0])
        for j,phase in enumerate(TEST):
            a=ax[i,j]
            g=w[w.phase==phase]
            a.scatter(g.pred_GP,g.D,s=12,alpha=.28,color=C[k],edgecolor='none',label='母图')
            a.plot(limit,limit,ls='--',color='#7e93a0',lw=1,label='完全校准')
            bins=pd.qcut(g.pred_GP,10,duplicates='drop')
            points=[]
            for no,(_,s) in enumerate(g.groupby(bins,observed=True)):
                if len(s):
                    points.append([s.pred_GP.mean(),s.D.mean()])
                    rows.append(dict(phase=phase,k=k,bin=no,n=len(s),prediction=s.pred_GP.mean(),actual=s.D.mean()))
            if points:
                a.plot(*np.array(points).T,'o-',lw=1.5,ms=4.5,color=C['ink'],label='等频分组均值')
            a.axhline(0,lw=.6,color=C['ink'])
            a.axvline(0,lw=.6,color=C['ink'])
            a.set(xlim=(limit[0]-pad,limit[1]+pad),ylim=(limit[0]-pad,limit[1]+pad),
                  xlabel='冻结读出预测 D（%）',ylabel='实际 D（%）')
            a.grid(alpha=.18)
            a.set_title(f'{LABELS[k]}  ·  {PH[phase]}')
    ax[0,0].legend(fontsize=9)
    fig.suptitle('留出校准    |    预测跨过零才改变选择，重复边界已合并',fontweight='bold',fontsize=14)
    csv('tables/calibration.csv',rows)
    finish(fig,'figures/calibration')

def utility():
    df=tab('tables/family.csv')
    allq=tab('tables/overall.csv').assign(family='equal')
    fig,ax=plt.subplots(2,2,figsize=(11.2,6),sharex=True,layout='constrained')
    for i,k in enumerate('PL'):
        for j,p in enumerate(TEST):
            g=pd.concat([df,allq])
            g=g[(g.phase==p)&(g.k==k)].set_index('family').loc[[*FAMILIES,'equal']]
            a=ax[i,j]
            for m,lab,col,off in [('W','族内空间 W',C['a'],.12),('U','实际收益 U',C['b'],-.12)]:
                y=np.arange(4,-1,-1)+off
                a.hlines(y,g[m+'_lo'],g[m+'_hi'],color=col,alpha=.72,lw=1.6)
                a.scatter(g[m],y,color=col,label=lab,s=27)
            a.axvline(0,color=C['ink'],lw=.7,zorder=-1)
            a.axvline(.02,color='#ac612a',ls='--',lw=1.2,label='实用界 0.02%')
            a.set_yticks(range(5),['四族等权']+[FN[f] for f in FAMILIES[::-1]])
            a.grid(axis='x',alpha=.24)
            a.set_title(f'{LABELS[k]}  ·  {PH[p]}')
    fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=3,loc='outside lower center')
    fig.suptitle('可选空间与实际收益（%）   |   线段为普通 95% 区间，主判定见联合带',fontsize=13,fontweight='bold')
    finish(fig,'figures/utility')

def curves():
    q=tab('tables/time_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for k,aa in zip('PL',axes):
        for a,b in zip(aa,(1,8)):
            u=q[(q.k==k)&(q.batch==b)&q.phase.isin(TEST)]
            for phase,ls in zip(TEST,['-','--']):
                g=u[u.phase==phase]
                z=g[~g.method.isin(['matched','GP_online','GP_cached'])].sort_values('mean_ms')
                a.plot(z.mean_ms,z.price,ls,lw=.8,color=C[k],alpha=.35)
                a.scatter(z.mean_ms,z.price,color=C[k],s=19,alpha=.65,marker='o' if phase==TEST[0] else 's',label='静态网格 · '+PH[phase])
                for m,mk,col,lab in [('GP_online','*','#d57719','在线 GP'),('GP_cached','^','#718792','预存特征'),('matched','D','#008273','预算混用')]:
                    s=g[g.method==m]
                    if len(s):
                        a.scatter(s.mean_ms,s.price,color=col,s=100 if mk=='*' else 34,marker=mk,
                              label=lab if phase==TEST[0] else None,edgecolor='white',linewidth=.4,zorder=4)
            a.set_xscale('log')
            a.set_xlabel('平均每图毫秒（对数轴）')
            a.set_ylabel('相对成本，越低越好')
            a.set_title(f'{LABELS[k]}  ·  每批 {b} 张')
            a.grid(alpha=.22)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=5)
    fig.suptitle('端到端耗时与全体留出图期望质量',fontweight='bold',fontsize=14)
    finish(fig,'figures/time')

def candidates(q,k):
    # Tightest pre-solve single-GP match, with deterministic root-ID ties.
    pairs=[]
    for f,g in q.groupby('family'):
        a=g[g.D>.05]
        b=g[g.D<-.05]
        if len(a) and len(b):
            for i in a.index:
                delta=abs(b['GP_'+k]-a.at[i,'GP_'+k])
                j=delta.idxmin()
                pairs.append((delta.at[j],i,j))
    result={}
    if pairs:
        _,i,j=min(pairs)
        result.update(match_A=q.loc[i],match_B=q.loc[j])
    if q.regret.max()>1e-10:
        result['largest_miss']=q.loc[q.regret.idxmax()]
    if not pairs:
        result['closest_to_zero']=q.loc[q.D.abs().idxmin()]
    return result

def cases(df,x):
    rows=[];findings={}
    for k in 'PL':
        for phase in TEST:
            u=df[(df.phase==phase)&(df.k==k)]
            items=candidates(u,k)
            findings[phase+'_'+k]=dict(has_pair='match_A' in items,has_error='largest_miss' in items,
                A_clear=int((u.D>.05).sum()),B_clear=int((u.D<-.05).sum()),n=len(u))
            for case,r in items.items():
                y=x[r.idx]
                g=np.random.default_rng(r.timing_seed)
                views=g.permutation(8)
                starts=g.permutation(100)
                z=load(r.matrix)
                v0,s0=int(views[0]),int(starts[0])
                acts={'A':(np.full(8,v0),starts[:8]),'B':(views,np.full(8,s0))}
                data=dict(root=r.root,coord=r.coord,xy=y,model=k,phase=phase,case=case,GP=r['GP_'+k],
                    GP_P100=r.GP_P100 if k=='P' else None,prediction=r.pred_GP,choice=r.strategy,
                    D=r.D,A=r.A,B=r.B,regret=r.regret,anchor=[v0,s0],strategy_results={},source=r.matrix,protocol=PROTOCOL)
                fig,axes=plt.subplots(1,2,figsize=(9,4.9),layout='constrained')
                for ax,(name,(v,s)) in zip(axes,acts.items()):
                    costs=z['C'][r.j,v,s]
                    paths=z['t'][r.j,v,s]
                    assert np.array_equal(prices(y,paths,s),costs)
                    j=int(costs.argmin())
                    path=paths[j]
                    points=y[np.r_[path,path[0]]]
                    data['strategy_results'][name]=dict(views=v,starts=s,prices=costs,paths=paths,best_index=j)
                    ax.plot(points[:,0],points[:,1],lw=1.4,color=C[name.lower()])
                    ax.scatter(y[:,0],y[:,1],s=9,color=C['ink'])
                    ax.scatter(*y[path[0]],marker='*',color='#d68627',s=120,edgecolors='white',lw=.5,zorder=3)
                    ax.axis('off')
                    ax.set_aspect('equal')
                    ax.set_title(f'{name}   实际 {costs[j]/1e6:.5f}     期望 {r[name]/1e6:.5f}',fontsize=11)
                fig.suptitle(f"{LABELS[k]}   {PH[phase]} · {FN[r.family]}    #{r.idx}      GP {r['GP_'+k]:.5f}    预测 {r.pred_GP:+.4f}%    D {r.D:+.4f}%",fontsize=12)
                base=f'cases/{phase}_{k}_{case}'
                finish(fig,base)
                save(base+'.json',data)
                rows.append(dict(phase=phase,k=k,case=case,family=r.family,root=r.root,idx=r.idx,A=r.A,B=r.B,
                    D=r.D,pred_GP=r.pred_GP,GP=r['GP_'+k],choice=r.strategy,regret=r.regret,path=base+'.json'))
    csv('cases/index.csv',rows)
    save('cases/support.json',findings)
    write('cases/README.md','# 配对与误选\n\n每批、每模型在同族内按原始单起点 GP 差最小选取 D 超出 ±0.05% 的异向配对。若任一方向无支持则只展示最接近零的图，并明确记录缺口。另取实际期望误选损失最大者。无正误选损失不展示误选。support.json 给出支持计数。金色星号是实际返回巡回的物理起点，两条路径共享同一抽样锚点，各从 8 条中选最短。JSON 保存全部 16 条候选（含共享锚点），图中实际长度按百万换算，单次输赢可能与期望相反。\n')
def main(timing=True):
    theme()
    q=tab('paired.csv.gz')
    q=q[q.phase.isin(TEST)]
    distributions(q)
    calibration(q)
    utility()
    cases(q,load('panels/inputs.npz')['x'])
    if timing:
        curves()
if __name__=='__main__':
    main()

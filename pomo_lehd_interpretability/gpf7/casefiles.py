"""Case selection is descriptive and is never used to estimate population rates."""
from .diagnostics import *
from .replay_cases import verify
OUT=Z/'casebook'
def joint(t):
    df=val(t,'pairs');p=df[(df.view=='0')&(df.variant=='original')&df.kind.isin(['E1','S1','M1','M2','M3','M8'])]
    ids=['i','kind','tier','m'];q=p[p.k=='P'].merge(p[p.k=='L'],on=ids,suffixes=('_P','_L')).copy()
    l=val(t,'edits_L');f=load(R/t/'readouts_L.npz')
    r=l.iloc[::2][ids].reset_index(drop=True)
    a=l.iloc[::2].reset_index(drop=True);b=l.iloc[1::2].reset_index(drop=True)
    for site in ['D4','D5','D6']:
        d=f[site+'__ridge'][:,labels.index('endpoint')]
        r[site+'_A']=d[::2];r[site+'_B']=d[1::2]
        r[site+'_reads']=(d[::2]<.5)&(d[1::2]>=.5)
    r['block_harms']=(a.block_reg+b.block_reg>a.native_reg+b.native_reg)
    r['restore_ok']=(a.restore_reg+b.restore_reg==0)
    r['wrong_fails']=(a.wrong_restore_reg+b.wrong_restore_reg>0)
    r['lost']=(a.info_read5>b.info_read5)&(a.native_M<b.native_M)
    r['highcancel']=val(t,'head_diagnostics').cancel
    q=q.merge(r,on=ids,validate='one_to_one')
    return q.assign(phase=t)
def make():
    T=['confirm','replica']
    q=pd.concat([joint(t) for t in T],ignore_index=True)
    e=q.kind.eq('E1');s=q.kind.eq('S1');z=e|s
    plans=[
    ('最近邻应立即访问',e&q.hitA_L&q.hitA_P,'A 侧唯一最优 n'),
    ('最近邻必须保留',e&q.takeB_L&q.takeB_P,'B 侧唯一最优 j，两个模型均提前取 n'),
    ('跨区端点严格反转',e&q.tier.eq('C1')&q.both_L,'E1，LEHD 双侧命中'),
    ('短边严格反转',s&q.tier.eq('C1')&q.both_L,'S1，禁边后恢复 n'),
    ('同图不同待访集合',e&q.tier.eq('C0'),'C0，等前缀成本'),
    ('普通动作反转',q.kind.eq('M1'),'M1'),
    ('职责变化而动作不变',q.kind.eq('M2'),'M2，两侧 n 均唯一最优'),
    ('职责不变但模型错误改选',q.kind.eq('M3')&q.hitA_L&~q.hitB_L,'M3，LEHD 从正确到错误'),
    ('POMO 对而 LEHD 错',z&q.both_P&~q.both_L,'严格反转两侧同时正确为准'),
    ('LEHD 对而 POMO 错',z&~q.both_P&q.both_L,'严格反转两侧同时正确为准'),
    ('两模型均正确',z&q.both_P&q.both_L,'严格反转两侧同时正确为准'),
    ('两模型均错误',z&~q.hitB_P&~q.hitB_L,'两模型 B 侧均错'),
    ('可读出但未选对',e&q.D5_reads&~q.both_L,'D5 Ridge 端点标签双侧命中，LEHD 动作未双中'),
    ('读出失败但行为正确',e&~q.D5_reads&q.both_L,'D5 Ridge 阈值 0.5 的失败，不排除其他编码'),
    ('POMO 的 Head 抵消',e&(q.highcancel>.9),'1−|合计|/绝对值和 > 0.9'),
    ('LEHD 中间响应随后丢失',e&q.lost,'同一最终投影作用于 D5 方向正确，D6 方向错误'),
    ('真实消息恢复成功',e&q.block_harms&q.restore_ok,'阻断导致动作损伤，原消息回填后正确'),
    ('恢复后仍然失败',e&q.block_harms&~q.restore_ok,'回填仅恢复原生行为，原生已有错误'),
    ('完整 GP 保持但行为变化',e&q.change_P,'同一图，待访状态改变'),
    ('恢复对照失败',e&q.restore_ok&q.wrong_fails,'错误供体恢复未能恢复正确行为'),
    ('职责消失后重选最近邻',s&q.both_L,'S1，B 返回 A 成功'),
    ('取消职责仍反转',q.kind.eq('M8'),'M8，禁止职责不足以解释反转'),
    ('单看符号漏掉第三候选',z&q.flip_L&~q.both_L,'LEHD 固定对符号反转，第三候选胜出'),
    ('端点反转独立复验',e&q.phase.eq('replica')&q.both_L,'复验，LEHD 双中'),
    ('短边反转独立复验',s&q.phase.eq('replica')&q.both_L,'复验，LEHD 双中')]
    chosen=set();index=[];cases=[]
    ops='native swap block restore matched_restore wrong_restore random other_head g_target g_equal'.split()
    store={}
    for t in T:
        for k in 'PL':
            a=val(t,'edits_'+k);store[t,k,'edit']=a.set_index(['i','kind','side'])
            u=val(t,'behavior');store[t,k,'act']=u[(u.k==k)&(u.view=='0')&(u.variant=='original')].set_index(['i','kind','side'])
    def add(doc,matches):
        replay=verify(doc)
        for h,z in zip(replay,doc['states']):z['verified_optimal_tail']=h['tail']
        fname=f'case_{len(cases)+1:02d}.json';save(OUT/fname,doc,pretty=True)
        entry={f:doc[f] for f in ['category','phase','pool','i','kind','tier','n','j','criterion']}
        entry.update(file=fname,matches=matches,steps=len(doc['states']))
        index.append(entry);cases.append(doc)
    for title,mask,detail in plans:
        v=q[mask].sort_values(['phase','i','kind'])
        if v.empty:index.append(dict(category=title,criterion=detail,matches=0));continue
        row=next((h for h in v.itertuples() if (h.phase,h.i) not in chosen),next(v.itertuples()))
        t,i,kd=row.phase,row.i,row.kind;chosen.add((t,i))
        info=read(R/t/'swap'/f'{i}.json.gz');g=info['cases'][kd];geo=read(R/t/'geo'/f'{i}.json.gz')
        state=[]
        for side,h in enumerate(g['pair']):
            r=h['edge'] or h['role'];mod={}
            for k in 'PL':
                id0=(i,kd,side);m=store[t,k,'act'].loc[id0];y=store[t,k,'edit'].loc[id0]
                mod[k]=dict(a=m.a,M=m.M,reg=m.reg,tail=m['tail'].tolist(),tour=m.tour,edits={op:dict(a=int(y[op+'_a']),reg=int(y[op+'_reg']),M=float(y[op+'_M'])) for op in ops})
                if k=='L':mod[k].update(endpoint_readout={x:getattr(row,x+('_A' if not side else '_B')) for x in ['D4','D5','D6']},layer_scores=[y['info_read'+str(j)] for j in range(1,7)])
                else:mod[k].update(heads=[y['info_head_'+str(j)] for j in range(8)],cancellation=row.highcancel)
            state.append(dict(p=h['p'],V=r['V'],best=r['best'],truth=r,endpoint=h['role'],wait=h['wait'],models=mod))
        add(dict(category=title,criterion=detail,phase=t,i=i,pool='swap',kind=kd,tier=row.tier,x=info['x'],lab=info['l'],n=g['n'],j=g['j'],e=g['e'],c=g['c'],opt=geo['opt'],optimum=geo['w'],states=state),len(v))
    for tag in T:
        y=groups(tag);x=inputs(tag)
        for k in 'LP':
            for event in ['B4','B6']:
                v=y[(y.k==k)&(y.H==1)&y[event]&y.taken&(y.r>0)&(y.m<=12)&(y.m>=4)]
                if not len(v):continue
                h=v.sort_values(['i','j']).iloc[0];i=int(h.i);idx=int(h.j);line=read(R/tag/'lines'/f'{i}.json.gz')
                tt=load(R/tag/f'native_{k}.npz')['t'][i].tolist();a=read(R/tag/'resources'/f'{i}.json.gz')[k];s0=a['a']['steps'][idx]
                state=dict(p=tt[:idx+1],V=int(h.V),best=s0['best'],wait=s0['wait'],models={k:dict(a=int(h.a),reg=int(h.r),tail=tt[idx+1:],tour=line[k]['comp']['cost'][-1])})
                add(dict(category='高结构自然损失 '+k+' '+event,criterion='H=1，自然轨迹，4≤m≤12，访问应推迟的最近邻',phase=tag,i=i,pool='natural',kind=event,tier='natural',x=x['x'][i],lab=x['lab'][i,0],n=int(h.nn),j=s0['best'][0],c=int(h.c),opt=int(h.opt),optimum=line['w'],states=[state],joint=a['joint'],root_cost=line[k]['comp']['cost'],required=s0['required'],necessary=s0['necessary']),len(v))
    assert len(chosen)>=20 and len(cases)>20
    table(OUT/'index.csv',index);write(OUT/'replay_cases.py',(SRC/'replay_cases.py').read_bytes())
    from .viewer import render
    write(OUT/'index.html',render(cases))
    print(len(cases),'verified,',len(chosen),'distinct paired roots')
if __name__=='__main__':make()

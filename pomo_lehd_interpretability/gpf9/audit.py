"""Read-only historical pairing. No V7 queue, inference or generator entry point."""
import zipfile
from .base import *

PH={'confirm':192,'replica':144,'ood':192}
VKEY='GPF7-20261229-roles-r1'

def old_start(tag,i):
    seed0=int(sha(f'{VKEY}/start/{tag}/{i}'.encode())[:15],16)
    return np.r_[0,np.random.default_rng(seed0).permutation(np.arange(1,100)),np.zeros(8,int)]
def summary(q):
    d=q.D.to_numpy()
    out=win(d)
    out.update(n=len(q),blocks=q.block.nunique(),cost_diff=(q.bestD-q.best8).mean(),
               a=q.a.mean(),b=q.b.mean(),rank_agree=rho(d,q.D_int.to_numpy()),
               sign_agree=np.mean(np.sign(d)==np.sign(q.D_int)))
    for a,t in [('',d),('_int',q.D_int.to_numpy())]:
        out.update({k+a:v for k,v in win(t).items()})
        for e in (0,.10):
            out.update({k+a+'_'+str(e):v for k,v in win(t,e).items() if k in ['A_win','B_win','tie']})
        for j in GPS:
            if j.startswith(q.k.iloc[0]):
                out['rho_'+j+a]=rho(q['GP_'+j].to_numpy(),t)
    return out

def audit():
    assert digest(OUT/'PROTOCOL.md')==PROTOCOL==sha(git('docs/experiments/GP_FUNCTIONAL_V9.md'))
    assert digest(V7/'integrity_manifest.json')==(V7/'integrity_manifest.sha256').read_text().split()[0]
    hist=read(V7/'integrity_manifest.json')['output']
    verified={}
    for f in ('base','panels','extra','net'):
        p=SRC.parent/'gpf7'/f'{f}.py'
        verified[f]=digest(p)
        assert verified[f]==sha(git(p.relative_to(ROOT)))
    env=read(ENVFILE)
    for k in 'PL':
        assert digest(env['model'][k]['path'])==env['model'][k]['sha256']
        assert env['params'][k]['param']==read(V7/'run/confirm/native.json')['params'][k]
    assert GP_HASH==sha(git(GPFILE.relative_to(ROOT)))==digest(GPFILE)
    zipfiles={p.name:zipfile.ZipFile(p) for p in V7.glob('*.zip')}
    inventory=[];pairs=[];errors=[];gpa=[];support=[]
    for tag,n in PH.items():
        base=V7/'run'/tag
        meta=pd.read_parquet(base/'meta.parquet')
        views=pd.read_csv(base/'views.csv',dtype={'seed':str})
        roots=pd.read_parquet(base/'roots.parquet').set_index(['i','k'])
        inputs=load(base/'inputs.npz')['x']
        f=load(base/'features.npz')['f']
        ident=read(base/'identities.json')
        old=pd.read_csv(base/'multi.csv',float_precision='round_trip')
        ix=meta.index[meta.rank_draw<6].to_numpy()
        assert len(ix)==n and len(old)==2*n and len(meta)==ident['n']==len(inputs)
        assert not old.duplicated(['i','k']).any()
        assert all(meta[h].equals(views[h]) for h in ['i','family','root','block','rank_draw','coord','canonical','seed'])
        assert (meta.i==meta.index).all() and meta.root.is_unique and meta.coord.is_unique
        assert f.shape==(len(meta),85) and np.isfinite(f).all()
        for a in meta.itertuples():
            assert a.coord==arrhash(inputs[a.i]) and a.canonical==canonical(inputs[a.i])
        for name,key in [('meta.parquet','forecast'),('inputs.npz','inputs'),('features.npz','features')]:
            assert digest(base/name)==ident[key]
        published={}
        for name in ['detail_multi.csv']+([] if tag=='ood' else ['meta.csv.gz','roots.csv.gz']):
            b=git((base/name).relative_to(ROOT))
            published[name]=pd.read_csv(io.BytesIO(b),compression='gzip' if name.endswith('.gz') else None)
            if name.startswith('detail'):
                assert sha(b)==digest(base/name)
            else:
                pub=published[name]
                if name.startswith('meta'):
                    np.testing.assert_allclose(pub[['i','blockno','GP_P','H']],meta[['i','blockno','GP_P','H']],atol=1e-12,rtol=0)
                else:
                    np.testing.assert_allclose(pub.set_index(['i','k']).gap.sort_index(),roots.gap.sort_index(),atol=1e-10,rtol=0)
            inventory.append(dict(phase=tag,k='PL',path=REV+':'+str((base/name).relative_to(ROOT)),sha256=sha(b),keys=len(published[name]),source='Git 原版',fields=','.join(published[name].columns)))
        linehash={}
        for i in ix:
            path=base/f'lines/{i}.json.gz'
            linehash[str(i)]=digest(path)
            assert linehash[str(i)]==hist[str(path.relative_to(V7))]
        save('audit/lines_'+tag+'.json',linehash)
        for name,count,use in [('multi.csv',n,'one,best8,best25,best100,bestD,mean100,meanD,diff,opt'),
                              ('multi_P.npz',n,'tours[108,100]'),('multi_L.npz',n,'tours[108,100]'),
                              ('views.csv',len(meta),'i,root,family,block,rank_draw,coord,canonical,seed'),
                              ('meta.parquet',len(meta),'identity,GP,H,h'),('roots.parquet',len(meta),'opt,tour,gap'),
                              ('features.npz',len(meta),'f[85]'),('inputs.npz',len(meta),'x[100,2]'),
                              ('identities.json',1,'hashes'),('detail_multi.csv',1,'mean_gap'),
                              ('native.json',1,'param,near,tie'),('lines/{i}.json.gz',n,'opt,w')]:
            path=base/name
            key=str(path.relative_to(V7))
            h=sha(dump(linehash)) if name.startswith('lines') else digest(path)
            if key in hist:
                assert hist[key]==h
            for zn,z in zipfiles.items():
                if key in z.NameToInfo:
                    zh=sha(z.read(key))
                    support.append(dict(archive=zn,key=key,sha256=zh,exact=zh==h))
                    assert zh==h,(zn,key)
            for k in 'PL':
                if name.startswith('multi_') and k!=name[6]:
                    continue
                inventory.append(dict(phase=tag,k=k,path=str(path.relative_to(ROOT)),sha256=h,keys=count,
                        source='本机原档',fields=use,manifest=key in hist or name.startswith('lines')))
        gp=forecasts(f)
        for c,v in gp.items():
            delta=abs(v-meta[c].values)
            assert delta.max()<1e-11,(c,delta.max())
            gpa.append(dict(phase=tag,formula=c,n=len(v),missing=(~np.isfinite(v)).sum(),
                            max_diff=delta.max(),distinct=len(np.unique(v)),mode_fraction=np.unique(v,return_counts=True)[1].max()/len(v),
                            minimum=v.min(),maximum=v.max(),mean=v.mean()))
        for k in 'PL':
            native=read(base/'native.json')
            raw=old[old.k==k].set_index('i')
            assert set(raw.index)==set(ix)
            summary0=published['detail_multi.csv'].set_index('k').loc[k]
            with np.load(base/f'multi_{k}.npz') as tours:
                assert len(tours.files)==n and set(tours.files)==set(map(str,ix))
                for i in ix:
                    y=inputs[i]
                    t=tours[str(i)]
                    assert t.shape==(108,100)
                    costs=prices(y,t,old_start(tag,i))
                    assert costs[0]==costs[100]
                    assert np.array_equal(y,d4(y,0))
                    for v in range(8):
                        assert np.array_equal(distance(y),distance(d4(y,v)))
                    line=json.loads(gzip.decompress((base/f'lines/{i}.json.gz').read_bytes()))
                    u=line['opt']
                    assert u==raw.at[i,'opt']==roots.at[(i,k),'opt']<=costs.min()
                    assert costs[0]==roots.at[(i,k),'tour']
                    s=costs[:100];d=costs[100:]
                    rec=dict(one=s[0],best8=min(s[:8]),best25=min(s[:25]),best100=min(s),mean100=s.mean(),
                             bestD=min(d),worstD=max(d),meanD=d.mean(),diff=np.sum(d!=d[0]))
                    assert all(raw.at[i,c]==v for c,v in rec.items()),(i,tag,k)
                    ai=fixed0(s)
                    A,B=rec['best8'],rec['bestD']
                    a=meta.loc[i,['root','family','block','rank_draw','coord','canonical','seed']].to_dict()
                    pairs.append(dict(phase=tag,i=i,k=k,opt=u,**rec,**a,**{c:t[i] for c,t in gp.items()},
                                 a=200*A/(A+B),b=200*B/(A+B),D=contrast(A,B),A_int=ai,D_int=contrast(ai,B),
                                 mean100_gap=100*(s.mean()/u-1),same_0_tour=np.array_equal(t[0],t[100])))
            gaps=100*(raw[summary0.index].div(raw.opt,axis=0)-1).mean()
            err=abs(gaps-summary0).max()
            assert err<=1e-8
            errors.append(dict(phase=tag,k=k,n=n,max_gap_error_pp=err,integer_discrepancies=0,
                        first_difference=None,observations=n*108,unique_cells=n*107,
                        native_near=next(q['near'] for q in native['rows'] if q['k']==k),**gaps))
        csv('audit/v7_inventory.csv',pd.DataFrame(inventory).assign(duplicates=0,missing=0,damaged=0))
        csv('audit/v7_pairs.csv',pairs)
    for z in zipfiles.values():
        z.close()
    csv('audit/v7_archives.csv',support)
    csv('audit/v7_recheck.csv',errors)
    csv('audit/v7_gp.csv',gpa)
    q=pd.DataFrame(pairs)
    rows=[]
    for tag,g in [*q.groupby('phase'),('regular',q[q.phase!='ood'])]:
        for (k,f),b in g.groupby(['k','family']):
            rows.append(dict(phase=tag,k=k,family=f,**summary(b)))
    df=pd.DataFrame(rows)
    csv('audit/v7_by_family.csv',df)
    save('audit/history.json',dict(protocol=PROTOCOL,source=REV,files=verified,models=env['params'],gp=GP_HASH,seed=VKEY,
           code=codes(),archives=list(zipfiles),state='verified',ts=now()))
    write('audit/v7_recovery.md',f"""# V7 逐图恢复
确认、复验、域外每个模型分别 192、144、192 张。共 528 张母图、1056 对，全部来自本机原档，无缺项、重复、损坏、重建或补算。
盘点范围为项目内 V7 原输出、忽略文件、三个 ZIP 索引、integrity_manifest 和 {REV} 的公开表。未指定额外归档。各文件及匹配副本见 v7_inventory.csv 与 v7_archives.csv。lines 哈希对应逐阶段 lines_*.json，包含所有入选图的逐文件哈希。
逐图按阶段和 i 配对，rank_draw < 6。108 行含同一组合两次，仅 107 个不同组合。逐边取整，原图闭环、排列、起点、方向等距、最优值、全部 CSV 字段及单轨迹通过。历史平均 Gap 最大绝对误差 {max(e['max_gap_error_pp'] for e in errors):.3g} 个百分点。未执行历史队列或重解码。确认和复验精简 meta 和 roots 由 Git 只读取得，域外未发布这两张精简表，使用本机完整表。参数哈希据历史锁交叉核对，实际模型加载另见 smoke。
v7_pairs.csv 保留原值，GP 用完整 AST 复算，v7_gp.csv 列出全阶段误差。v7_by_family.csv 中 A 为 best8，B 为 bestD，正 D 有利 A，默认 ±0.05。_int 只积分固定 0 后另外 7 起点，rank_agree 为两版 D 的秩相关。两种 W 都保留固定朝向和锚点偏差，未观测其余 693 个组合。regular 仅合并两个常规批次作描述，域外独列。""")
    print(df[['phase','k','family','n','A_win','B_win','W','W_int','rho_P','rho_P100','rho_L','rho_P_int','rho_P100_int','rho_L_int']].round(4).to_string(index=False))
    print(df.groupby(['phase','k'])[['W','W_int']].mean())
if __name__=='__main__':
    audit()

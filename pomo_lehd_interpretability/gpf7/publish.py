"""Chinese report and fully local reading edition."""
from .tables import *
import markdown,html
def fmt(x,d=4):
    if pd.isna(x):return '—'
    if isinstance(x,(np.floating,float)):return f'{x:.{d}f}'
    return str(x)
def lines(head,rows,d=4):
    return '\n'.join('| '+' | '.join(fmt(x,d).replace('|','∣').replace('\n',' ') for x in row)+' |' for row in [head,['---']*len(head),*rows])
def pair(a,v):return f"{a[v]:.4f}"
def interval(y):return f"{y.estimate:.4f} [{y.low:.4f}, {y.high:.4f}]"
def names(t):return dict(confirm='确认',replica='复验',ood='分布外',dev='开发',pilot='验收',cal='校准')[t]
def kn(k):return {'L':'LEHD','P':'POMO'}[k]
def tf(v):return f'{v*100:.2f}%'
def fig(kind):
    f=val('confirm','detail_behavior.csv')
    colors=['#006d65','#3d5e94','#b8582d']
    parts=['<svg viewBox="0 0 920 324" role="img" aria-label="方向、翻号与双侧命中率对照" xmlns="http://www.w3.org/2000/svg" style="width:100%;font-family:system-ui,sans-serif">','<rect width="920" height="324" fill="#f3f7f7" rx="12"/>']
    for j,n in enumerate(['偏好方向正确','候选分差翻号','双侧动作正确']):
        x=240+j*190
        parts.append(f'<rect x="{x}" y="24" width="20" height="14" rx="2" fill="{colors[j]}"/><text x="{x+27}" y="36" font-size="15" fill="#19374a">{n}</text>')
    for i,(c,k) in enumerate([(h,w) for h in ['E1','S1'] for w in 'LP']):
        r=f[(f.k==k)&(f.kind==c)&(f.tier=='C1')].iloc[0];y=i*63+73
        parts.append(f'<text x="24" y="{y+10}" font-size="17" font-weight="bold" fill="#18374b">{("端点" if c=="E1" else "短边")} · {kn(k)}</text>')
        for a,n in enumerate(['direction','flip','both']):
            w=660*r[n];z=y-15+a*16
            parts.extend([f'<rect x="174" y="{z}" width="{w:.2f}" height="12" fill="{colors[a]}"/>',f'<text x="{181+w:.2f}" y="{z+11}" fill="{colors[a]}" font-size="13">{tf(r[n])}</text>'])
    parts.append('<text x="24" y="314" font-size="13" fill="#526777">确认  ·  C1 每类 640 个母图  ·  每种颜色均按全部配对计算</text></svg>')
    return ''.join(parts)
def make():
    p=(SRC/'report_body.md.in').read_text()
    m={}
    f=tab(OUT/'01.csv')
    m['SCALE']=lines(['阶段','自然根','自然区块','挑战池','挑战区块','E1 C0 / C1','S1 C0 / C1'],[[r['面板'],r['自然母图'],r['自然区块'],int(r['挑战池']),int(r['挑战区块']),str(int(r['E1 C0']))+' / '+str(int(r['E1 C1'])),str(int(r['S1 C0']))+' / '+str(int(r['S1 C1']))] for _,r in f.iterrows()])
    rows=read('checks/math.json');key='case NE N0 DE D0 T T0 Gamma price'.split()
    m['MATH']=lines(['状态','NE','N0','DE','D0','T','T₀','Γ','职责价','最优动作'],[[r[k] for k in key]+[r['optimal'][0][1]] for r in rows])
    v={t:val(t,'primary.csv').set_index('key') for t in PHASES}
    a,b=v['confirm'],v['replica']
    rows=[]
    for j,r in enumerate(H,1):
        q='H'+str(j);u,w=a.loc[q],b.loc[q]
        rows.append([q+' '+r,str(u.n)+' / '+str(w.n),interval(u),interval(w),f'{u.holm:.5f} / {w.holm:.5f}','通过' if u.supported and w.supported else '未确立'])
    m['PRIMARY']=lines(['预定对比','根数','确认及区间','复验及区间','校正 p','双批'],rows)
    roots=readall('roots');roots=roots[roots.phase!='ood']
    def rootmean(cols,labels):
        return lines(['模型','批次',*labels],[[kn(k),names(t),*z[cols].mean().tolist()] for (k,t),z in roots.groupby(['k','phase'])])
    m['COST']=rootmean('gap count endpoint zu pair internal zb'.split(),['总 Gap','跨区次数','端点','其中 Z_U','配对','区内','其中 Z_B'])
    m['STEPS']=rootmean('stepU stepB residual window anyB4 anyB5 anyB6'.split(),['端点','短边','剩余','两步并集','B4 取 NN','B5 取 NN','B6 取 NN'])
    m['MATCH']=lines(['模型和结构','确认 100 次匹配','独立复验 100 次匹配'],[[nm,*[interval(val(t,'posthoc_match100_stats.csv').set_index('key').loc[key]) for t in PHASES[:2]]] for key,nm in [('L_u_net','LEHD G → Z_U'),('L_b_net','LEHD G → Z_B'),('P_b_net','POMO GP → Z_B'),('P_u_net','POMO GP → Z_U')]])+'\n\n100 次为追加的稳定性检查，保留原 20 次及其共同支持，不改变冻结主检验。'
    z=tab(OUT/'10.csv');rows=[]
    for (version,k,t),q in z[z.版本.isin([6,7])&z.面板.ne('分布外')].groupby(['版本','模型','面板']):
        a,b=q[q.H==0].iloc[0],q[q.H==1].iloc[0]
        def nn(a):return f"{a['取NN错误数']}/{a['事件数']} · "+tf(a['选NN率'])
        rows.append([f'V{version}',k,t,nn(a),nn(b),b['损失 pp']-a['损失 pp']])
    m['B4']=lines(['版本','模型','面板','普通组','困难组','B4 损失差 pp'],rows)
    q=val('confirm','Bclasses.csv');rows=[]
    for label in ['B'+str(i) for i in range(1,9)]:
        y=q[q.label==label]
        rows.append([label,*[tf(y.loc[(y.k==k)&(y.H==h),c].iloc[0]) for k in 'LP' for h in [0,1] for c in ['rate','hit']]])
    m['BCLASS']=lines(['确认','L 普取NN','L 普命中','L 难取NN','L 难命中','P 普取NN','P 普命中','P 难取NN','P 难命中'],rows)
    q=readall('discrimination.csv')
    m['DISC']=lines(['批次','模型','H','应访时取 NN','B4 取 NN','辨别差','平均偏好','平衡准确率','d′'],[[names(h.phase),kn(h.k),h.H,*map(tf,[h.now,h.wait,h.role,h.preference,h.balanced]),h.dprime] for h in q.itertuples() if h.phase!='ood'])
    nat={t:val(t,'natural_stats.csv').set_index('key') for t in PHASES}
    m['RISK']=lines(['风险交互层级','确认（概率百分点）','复验（概率百分点）'],[[f'M{j} '+name,*[interval(nat[t].loc['H3' if j==2 else f'L_M{j}']) for t in PHASES[:2]]] for j,name in enumerate(['原始','区块和阶段','局部几何','动作优化代价','等待和职责价格','前缀错误','原生状态及分数'])])
    q=readall('detail_behavior.csv')
    m['SWAP']=lines(['条件','批次','模型','根','方向','翻号','A 命中','B 命中','双中','动作 pp'],[[r.kind+' '+r.tier,names(r.phase),kn(r.k),r.n,*map(tf,[r.direction,r.flip,r.A,r.B,r.both]),r.loss] for r in q.itertuples() if r.phase!='ood' and (r.kind in ['E1','S1'] or r.tier=='C1' and r.kind in ['M1','M3'])])
    y=val('confirm','detail_common.csv');namesrc={'O':'最优正向','R':'最优反向','N':'NN','L':'LEHD','P':'POMO'}
    m['COMMON']=lines(['确认来源','决策模型','命中','当前损失','随后损失','交接完整 Gap'],[[namesrc[r.src],kn(r.k),tf(r.hit),r.rpp,r.future,r.gap] for r in y.itertuples() if r.k in 'PL' and len(r.k)==1])
    z=readall('discovery.csv');rows=[]
    for k,h in [('L','zu'),('P','zb'),('P','order')]:
        for tag in PHASES[:2]:
            v=z[(z.target==h)&(z.k==k)&(z.phase==tag)].set_index('method')
            rows.append([names(tag),kn(k)+' '+h,*v.loc[['GP_P','GP_L','ratio','relational','mst_density','interaction','HGB'],'R2'].tolist()])
    m['GP']=lines(['批次','目标','P GP','L GP','MST 占比','关系几何','MST+密度','交互样条','HGB'],rows,3)
    z=readall('detail_probe.csv');rows=[]
    for kind,col in [('E1','endpoint'),('S1','edge')]:
        for k,site in [('P','P6'),('P','product'),('L','strong'),('L','rand_D5'),('L','D3'),('L','D4'),('L','D5'),('L','D6'),('L','geo_D5')]:
            y=z[(z.k==k)&(z.kind==kind)&(z.method=='ridge')&(z.tier=='C1')&(z.site==site)&(z.target==col)].set_index('phase')
            rows.append([kind,site,*[y.at[tag,c] for c in ['auc','direction','paired_correct'] for tag in PHASES[:2]]])
    m['PROBE']=lines(['真值','位置','AUC 确','AUC 复','方向确','方向复','双中确','双中复'],rows,3)
    z=readall('detail_layer.csv').query("tier=='C1' and kind=='E1' and phase!='ood'")
    m['LAYERS']=lines(['面板','层','消息范数','候选变化范数','中间方向','远端到候选','远端到当前','远端到回程','候选替换'],[[names(r.phase),r.layer,r.msg,r.response,tf(r.proxy_direction),r.route,r.cur,r.home,r.pair] for r in z.itertuples()])
    m['ROUTES']=lines(['局部路径','类型','确认 H7 型对比','复验 H7 型对比'],[[kn(k),kind,*[interval(val(t,'challenge_stats.csv').set_index('key').loc[k+'_'+kind+'_H7']) for t in PHASES[:2]]] for k in 'LP' for kind in ['E1','S1','M1','M3']])
    rows=[]
    for ix in [3,4,9,13,14,15,16,17,18,23]:
        d=read(f'casebook/case_{ix:02d}.json')
        def seq(s):return ' → '.join(str(a['best'][0] if s=='*' else a['models'][s]['a']) for a in d['states'])
        rows.append([ix,d['category'],d['i'],d['kind']+' '+d['tier'],seq('*'),seq('P'),seq('L')])
    m['CASES']=lines(['编号','展示条件','确认根','挑战','最优','POMO','LEHD'],rows)
    ss=['原有最优集合因前序失误被排除，后生端点在正损失之后出现。','LEHD 新生相对既有的调整风险增量 13.81、19.53 个百分点。POMO 的起始身份差未稳定复验。','等待长度的部分关联在 LEHD 复现，POMO 区间跨零。','合并表示提升 A_future 差分读出，精确职责价格未稳定胜过几何。','两模型职责与普通反转的双重差分在确认批区间跨零。','POMO 对等距方向敏感，回程角的单独作用未稳定。','平均方向响应有一定稳定性，同一根的具体决策常变化。','阶段分层存在差异。长余程严格反转无支持。','LEHD D5 对端点及短边都有迁移，不能认定职责专用。','特定目标有互补预测收益，GP 不可替代性未成立。','额外起点复制 LEHD 困难组误选增多。','未见结构复现行为与消息响应，GP 的跨分布关联有限。']
    sec=[x for x in (Z/'part_8.txt').read_text().splitlines() if re.match(r'^S\d+ ',x)]
    assert len(sec)==len(ss)==12
    m['SECONDARY']=lines(['编号','次级假设','结果'],[[s.split()[0],s.split(' ',1)[1],v] for s,v in zip(sec,ss)])
    table('secondary_hypotheses.csv',[dict(key=f'S{i+1}',target=s,verdict=v) for i,(s,v) in enumerate(zip(sec,ss))])
    m['LEVELS']=lines(['层级','证据','判定','边界'],EVIDENCE)
    m['AUDIT']=lines(['面板','原始配对','独立重算动作数含职责','全枚举状态','P 最大分差误差','H3 重算最大误差'],[[names(t),read(f'independent_replay/{t}.json')['pairs'],read(f'independent_replay/all_roles_{t}.json')['challenge']['actions'],read(f'independent_replay/{t}.json')['full_enumeration_states'],f"{read(f'independent_replay/{t}.json')['P']['max_abs']:.2e}",f"{read(f'independent_replay/H3_{t}.json')['max_error']:.2e}"] for t in PHASES])
    m['LIST']='### 核心表索引\n\n'+'\n'.join(f'- [{i:02d}　{v}](tables/{i:02d}.csv)' for i,v in enumerate(TITLES,1))
    for k,v in m.items():
        assert '<!--'+k+'-->' in p,k
        p=p.replace('<!--'+k+'-->',v)
    assert not re.search(r'<!--(?!PLATE)',p)
    q=(Z/'docs/科学问题.md').read_text();proof=(Z/'docs/数学证明.md').read_text();brief=(Z/'docs/摘要.md').read_text()
    assert len(re.findall('^## [0-9][0-9]　',q,re.M))==30
    write('研究报告.md',p.replace('<!--PLATE-->','')+'\n\n'+q+'\n\n'+proof)
    write('研究摘要.md',brief)
    viz=fig('E1')
    write('docs/方向与命中.svg',viz)
    def convert(s):return markdown.markdown(s,extensions=['tables','fenced_code','toc']).replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    nav=[('findings','研究结果',p),('questions','三十问',q),('math','数学证明',proof)]
    body=''.join(f'<section id="{i}">'+convert(s)+'</section>' for i,name,s in nav)
    body=body.replace('<!--PLATE-->',viz)
    assert '<svg' in body
    write('研究报告.html',STYLE+body+'</main></body></html>')
STYLE='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>动态结构职责与节点未来价值 · GP Functional V7</title>
<style>
*{box-sizing:border-box}body{font:17px/1.85 system-ui,"Noto Sans CJK SC",sans-serif;margin:0;background:#f5f6f3;color:#193046}nav{display:flex;align-items:center;gap:1.4rem;flex-wrap:wrap;padding:14px 5%;background:#142e42;position:sticky;top:0;z-index:5;font-size:15px}nav a{color:white}nav b{color:#97ddc9;margin-right:auto;letter-spacing:.08em}main{max-width:1120px;margin:0 auto;background:white;padding:26px clamp(14px,5vw,75px) 90px}h1{font-size:clamp(28px,4vw,42px);line-height:1.35;letter-spacing:-.02em;color:#102d40}h2{border-top:1px solid #b1c7c8;margin-top:2em;padding-top:.8em;color:#124954;font-size:25px}h3{font-size:20px;color:#165762}h2,h3,section{scroll-margin-top:100px}strong{color:#075c53}a{color:#00675c;text-decoration:none}a:hover{text-decoration:underline}.scroll{overflow-x:auto;margin:24px 0;border:1px solid #d5e0e1;border-radius:6px}table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:9px 13px;white-space:nowrap}tr:nth-child(even){background:#f1f6f6}th{background:#134864;color:white;font-weight:600}td:last-child{white-space:normal}td:first-child{font-weight:600}pre{font-size:14px;background:#f1f6f6;padding:16px;overflow:auto}#questions h2{font-size:20px}li{padding:.2rem 0}svg{display:block;margin:24px auto}@media print{nav{display:none}main{max-width:100%;padding:0}body{font-size:11pt}.scroll{overflow:visible}table{font-size:8pt}th,td{white-space:normal;padding:3px}h2,h3{break-after:avoid}tr{break-inside:avoid}th{background:white;color:#123}}
</style></head><body><nav><b>GP FUNCTIONAL　/　07</b><a href="#findings">研究结果</a><a href="#questions">三十问</a><a href="#math">数学证明</a><a href="casebook/index.html">案例回放</a><a href="GP_FUNCTIONAL_V7.xlsx">核心工作簿</a></nav><main>'''
if __name__=='__main__':make()

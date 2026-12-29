from .base import asjson
def render(cases):
    return '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7 案例回放</title><style>
body{background:#f5f6f3;color:#142d42;font:16px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;margin:0}main{max-width:1220px;margin:auto;padding:28px 4vw}small,b{color:#136764}h1{font-size:28px;margin:0}select,button{background:white;color:#19374a;font:inherit;border:1px solid #b6c8c6;border-radius:6px;padding:6px;max-width:100%;cursor:pointer}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:20px}.card{background:white;border:1px solid #dae4e2;padding:20px;border-radius:10px}svg{width:100%;max-height:53vh}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:4px;text-align:right;border-bottom:1px solid #e7ebec}input{accent-color:#15716a}th:first-child,td:first-child{text-align:left}summary{cursor:pointer}span{margin-right:14px}a{color:#186760}p{margin:12px 0}details{overflow-wrap:anywhere}footer{font-size:14px;color:#556373}#stage{font-variant-numeric:tabular-nums}</style><main>
<small>GP FUNCTIONAL V7　/　物理节点回放</small><h1>同一节点何时应该保留</h1>
<p><select id="pick"></select> <button id="prev">上一例</button> <button id="next">下一例</button> <a id="src">原始数据</a></p>
<p id="meta"></p>
<p><label><input id="history" type=checkbox>显示完整历史</label>　<label><input id="labels" type=checkbox checked>节点编号</label>　续解 <select id="path"><option value="opt">精确最优</option><option value="L">LEHD</option><option value="P">POMO</option></select>　<input id="pos" type=range min=0 max=16 value=16><b id="stage"></b></p>
<p><span style="color:#006e60">● 区域一</span><span style="color:#345da5">● 区域二</span><span style="color:#cf621c">◎ 最近邻 n</span><span style="color:#952b79">◎ 竞争者 j</span>黑方框为当前节点，虚线标示目标短边</p>
<section class="grid" id="cards"></section><footer><p>图中只显示当前合法候选、起点和当前节点。灰色点为历史节点。绿色路径显示所选续解，最后一步闭环。模型分差为裁剪前 n 减 j，仅在模型内比较。动作损失包含最优后续，整条续解的超额成本另列。两项均以全局最优巡回长度归一化。</p>
<p>案例用于解释及复算。收录条件与命中数见 <a href="index.csv">索引</a>。可在本目录用 Python 3 运行 replay_cases.py 校验整数动作价值。</p></footer>
<script>const docs='''+asjson(cases).decode()+''';
const get=id=>document.getElementById(id),sel=get('pick'),pos=get('pos');
sel.innerHTML=docs.map((d,i)=>'<option value="'+i+'">'+(i+1)+'　'+d.category+'</option>').join('');
function draw(){
let i=+sel.value,d=docs[i],top=101-d.states[0].p.length;
for (let o of get('path').options) o.disabled=o.value!=='opt' && !(o.value in d.states[0].models);if(get('path').selectedOptions[0].disabled)get('path').value='opt';pos.max=top;get('stage').textContent=pos.value+' / '+top;
get('meta').textContent=[d.phase,d.pool+' '+d.i,d.kind,d.tier,d.criterion,'L* = '+d.opt].join('　·　');
get('src').href='case_'+String(i+1).padStart(2,'0')+'.json';
get('cards').innerHTML=d.states.map((s,k)=>{
let x=d.x.map(v=>[28+440*v[0],468-440*v[1]]),poly=(p,color,width)=>'<polyline points="'+p.map(h=>x[h].join(',')).join(' ')+'" stroke="'+color+'" fill="none" stroke-width="'+width+'"/>',svg='';
let p=s.p,h=get('history').checked,v=s.models[get('path').value],tour=v?v.tail:s.verified_optimal_tail;
if(h)svg+=poly(p,'#c5d0d3',1);
if(d.e)svg+='<g stroke-dasharray="6 4">'+poly(d.e,'#ae4291',4)+'</g>';
svg+=poly([d.c,...tour,0].slice(0,+pos.value+1),'#14a78b',2.4);
for(let [id,[a,b]] of x.entries()){
let old=p.includes(id)&&id!==d.c&&id!==0;if(old&&!h)continue;
let C=old?'#bec9cc':d.lab[id]?'#345da5':'#006e60';
if(id===d.c)svg+='<rect x="'+(a-8)+'" y="'+(b-8)+'" width="16" height="16" fill="#142d42"/>';
if(id===d.n||id===d.j)svg+='<circle cx="'+a+'" cy="'+b+'" r="10" stroke="'+(id===d.n?'#cf621c':'#952b79')+'" stroke-width="3" fill="none"/>';
svg+='<circle cx="'+a+'" cy="'+b+'" r="'+(old?2:5.3)+'" fill="'+C+'"><title>'+id+'　'+d.x[id]+'</title></circle>';
if(!old&&get('labels').checked)svg+='<text x="'+(a+7)+'" y="'+(b-7)+'" style="paint-order:stroke;stroke:white;stroke-width:3;font:bold 13px system-ui">'+(id===0?'s ':id===d.c?'c ':id===d.n?'n ':id===d.j?'j ':'')+id+'</text>'}
let costs=Object.entries(s.models).map(([k,v])=>'<tr><td>'+(k==='P'?'POMO':'LEHD')+'</td><td>'+v.a+'</td><td>'+(v.M===undefined?'—':v.M.toFixed(3))+'</td><td>'+(100*v.reg/d.opt).toFixed(4)+'</td><td>'+(100*(v.tour-s.V)/d.opt).toFixed(4)+'</td></tr>').join('');
let w=s.truth;
return '<article class=card><b>'+(d.pool==='natural'?'自然状态':k?'状态 B':'状态 A')+'　最优动作 '+s.best.join(' / ')+'</b><svg viewBox="0 0 500 500">'+svg+'</svg><div>V(P) = '+s.V+'　等待 '+s.wait.join(' / ')+' 步</div>'+(w?'<div>T = '+w.T+'　T₀ = '+(w.T0??'不可行')+'　职责价格 '+(w.price??'不可行')+'</div>':'')+'<table><tr><th>模型</th><th>动作</th><th>分差</th><th>动作 pp</th><th>续解 pp</th></tr>'+costs+'</table><details><summary>有序前缀与续解</summary>'+p.join(' → ')+' <b>→ '+tour.join(' → ')+' → 0</b></details></article>'}).join('')}
function change(i){sel.selectedIndex=(i+docs.length)%docs.length;pos.max=101-docs[sel.selectedIndex].states[0].p.length;pos.value=pos.max;draw()}
sel.onchange=()=>change(sel.selectedIndex);get('prev').onclick=()=>change(sel.selectedIndex-1);get('next').onclick=()=>change(sel.selectedIndex+1);
for(let id of ['pos','history','path','labels'])get(id).oninput=draw;change(0)
</script></main></html>'''

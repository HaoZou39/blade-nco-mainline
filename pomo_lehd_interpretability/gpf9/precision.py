"""Post-timing diagnostic. Replay the very first split under both FP32 shapes.

This is separate from formal decoding and is never used to change a matrix.
"""
from .inference import nw, torch, init
from .scoring import GRID
from .base import *

@torch.inference_mode()
def next_step(k,x,prefix,nx,b,targets):
    # The models have no interactions across examples in eval mode.
    # Replicate one graph/prefix to preserve both GEMM shapes.
    xx=nw.tensor(np.repeat(x[None],nx,0))
    model=nw.adapters[k].model
    d=model.decoder
    e=model.encoder(xx).index_select(0,torch.zeros(b,device='cuda',dtype=torch.long))
    ix=torch.arange(b,device='cuda')
    first=torch.full_like(ix,int(prefix[0]))
    cur=torch.full_like(ix,int(prefix[-1]))
    legal=np.setdiff1d(np.arange(100),prefix)
    ids=nw.tensor(np.tile(legal,(b,1)))
    if k=='P':
        mask=torch.zeros((b,100),device='cuda',dtype=torch.bool)
        mask.scatter_(1,ids,True)
        pack=nw.net.pack(None,e)
        raw=nw.net.context(pack,first[:,None],cur[:,None],mask[:,None])['raw'][:,0]
        z=10*torch.tanh(raw.gather(1,ids))
    else:
        h=torch.cat([d.embedding_first_node(e[ix,first])[:,None],e[ix[:,None],ids],
                    d.embedding_last_node(e[ix,cur])[:,None]],dim=1)
        for layer in d.layers:
            h=layer(h)
        z=d.Linear_final(h)[:,1:-1,0]
    p=z.softmax(1)
    y=ids.gather(1,p.argmax(1,keepdim=True))
    chosen=int(y[0,0])
    j=np.searchsorted(legal,targets)
    vv=nw.array(z[0]).astype(float)
    prob=nw.array(p[0]).astype(float)
    return dict(action=chosen,unique=int(len(np.unique(nw.array(y)))),
                gap=float(vv[j[0]]-vv[j[1]]),probability_gap=float(prob[j[0]]-prob[j[1]]),
                top_margin=float(np.sort(vv)[-1]-np.sort(vv)[-2]),
                below_top=float(vv.max()-vv[j].min()))

@torch.inference_mode()
def main():
    rows=tab('audit/timing_differences.csv')
    if not len(rows):
        save('audit/precision.json',dict(total=0))
        return
    init()
    q=tab('manifest.csv').set_index(['idx','k'])
    plans=load('panels/inputs.npz')['x']
    details=[]
    seen=set()
    for r in rows.itertuples():
        key=(r.k,r.idx,r.s,r.v,r.batch,r.method,r.first_step,r.reference_node,r.actual_node)
        if key in seen:
            continue
        t=q.loc[(r.idx,r.k),:]
        pack=load(r.record)
        position=int(np.flatnonzero(pack['idx']==r.idx)[0])
        name=(str(position//r.batch)+'_') if r.method=='matched' else ''
        pos=position%r.batch if name else position
        method=str(pack[name+'decision'][pos])
        v,s=GRID[method]
        count=min(r.batch,800//(v*s))
        shape=(count*v,count*v*s)
        assert len(set(pack[name+'decision']))==1
        seen.add(key)
        z=load(t.npz)
        prefix=z['t'][t.j,r.v,r.s,:r.first_step]
        uv=np.flatnonzero((pack[name+'v'][pos]==r.v)&(pack[name+'s'][pos]==r.s))
        assert len(uv)==1
        h=pack[name+'tour'][pos,uv[0]]
        assert np.array_equal(prefix,h[:r.first_step]) and h[r.first_step]==r.actual_node
        y=d4(plans[r.idx],r.v).astype('f')
        a=[r.reference_node,r.actual_node]
        old=next_step(r.k,y,prefix,3,128,a)
        new=next_step(r.k,y,prefix,*shape,a)
        same=(old['action']==a[0] and new['action']==a[1])
        details.append(dict(phase=r.phase,k=r.k,idx=r.idx,s=r.s,v=r.v,batch=r.batch,method=r.method,
            actual=method,step=r.first_step,ref_node=a[0],node=a[1],x_batch=shape[0],decode_batch=shape[1],
            reproduced=same,**{'offline_'+c:w for c,w in old.items()},**{'online_'+c:w for c,w in new.items()}))
    df=pd.DataFrame(details)
    csv('audit/precision.csv',df)
    ans=dict(total=len(rows),unique_shapes=len(df),unique_cells=len(rows.drop_duplicates(['k','idx','s','v'])),
          reproduced=int(df.reproduced.sum()),max_two_action_distance=float(df[['offline_below_top','online_below_top']].max().max()),
          median_two_action_distance=float(df[['offline_below_top','online_below_top']].max(1).median()),
          source=digest(__file__),protocol=PROTOCOL)
    print('FP32 shape replay',ans)
    save('audit/precision.json',ans)
    for a in nw.adapters.values():
        a.verify_unchanged()
if __name__=='__main__':
    main()

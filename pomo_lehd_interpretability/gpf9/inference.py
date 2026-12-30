"""FP32 end-to-end decoding. CUDA graphs replay the same ordered greedy steps."""
from .base import *
from .panels import panel
from ..gpf import network as nw
from ..adapters import parameter_hash
import torch,platform,scipy

BS=128
def init():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','V8 reserves GPU 1'
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(1426)
    nw.init()
    env=read(ENVFILE)
    params=read(V7/'run/confirm/native.json')['params']
    for k,a in nw.adapters.items():
        a.verify_unchanged()
        assert a.epoch==env['model'][k]['epoch'] and a.checkpoint_sha==env['model'][k]['sha256']
        assert parameter_hash(a.model)==env['params'][k]['param']==params[k]
        assert all(p.dtype==torch.float32 for p in a.model.parameters())
    hw=dict(device=torch.cuda.get_device_name(),cuda=torch.version.cuda,python=platform.python_version(),
            torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
            platform=platform.platform(),fp32=True,tf32=False,params=params,models=env['model'],physical_gpu=0,
            seed=1426,protocol=PROTOCOL,batch=BS,source=REV,decoder=digest(__file__))
    save('environment.json',hw)
    return hw

def vendor(x,s,k):
    ad=nw.adapters[k]
    ad.initialize_instance(x,torch.arange(100,device=x.device).expand(len(x),-1))
    ad.initialize_start(s)
    for j in range(1,99):
        ad.advance_state(ad.forward_action_distribution(False).reshape(-1),check=False)
    y=ad.prefix().long()
    return torch.cat([y,4950-y.sum(1,keepdim=True)],1)

def greedy(k,x,first,index,track):
    model=nw.adapters[k].model
    dec=model.decoder
    e=model.encoder(x).index_select(0,index)
    b=len(first)
    rows=torch.arange(b,device=e.device)
    avail=torch.arange(100,device=e.device).expand(b,-1)
    avail=(avail+100*(avail==first[:,None])).sort(1).values[:,:99]
    if k=='P':
        pack=nw.net.pack(None,e)
        mask=torch.ones((b,100),dtype=torch.bool,device=e.device)
    else:
        goal=dec.embedding_first_node(e[rows,first])[:,None]
    t=[first];gaps=[]
    for j in range(1,99):
        cur=t[-1]
        if k=='P':
            mask.scatter_(1,cur[:,None],False)
            raw=nw.net.context(pack,first[:,None],cur[:,None],mask[:,None])['raw']
            z=10*torch.tanh(raw[:,0].gather(1,avail))
        else:
            h=torch.cat([goal,e[rows[:,None],avail],dec.embedding_last_node(e[rows,cur])[:,None]],1)
            for layer in dec.layers:
                h=layer(h)
            z=dec.Linear_final(h)[:,1:-1,0]
        if track:
            top=z.topk(2,1).values
            gaps.append(top[:,0]-top[:,1])
        chosen=avail.gather(1,z.softmax(1).argmax(1,keepdim=True))[:,0]
        t.append(chosen)
        avail=(avail+100*(avail==chosen[:,None])).sort(1).values[:,:-1]
    t.append(avail[:,0])
    return torch.stack(t,1).to(torch.uint8),torch.stack(gaps,1) if track else None

class Graph:
    """Static shapes, dynamic physical starts, orientation/graph indices and coordinates."""
    def __init__(self,k,nx,b,track=False):
        self.k=k
        self.x=torch.zeros((nx,100,2),device='cuda')
        self.s=torch.zeros(b,dtype=torch.long,device='cuda')
        self.ids=torch.zeros_like(self.s)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                greedy(k,self.x,self.s,self.ids,track)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.t,self.g=greedy(k,self.x,self.s,self.ids,track)
    def __call__(self,x,s,ids):
        self.x.copy_(torch.from_numpy(x),non_blocking=True)
        self.s.copy_(torch.from_numpy(s),non_blocking=True)
        self.ids.copy_(torch.from_numpy(ids),non_blocking=True)
        self.graph.replay()
        return self.t,self.g

def block_path(phase,k,b,f):
    return Path('costs')/phase/k/f'{b:02d}_{f}.npz'
def valid(p,ids,k):
    ref=(OUT/p).with_suffix('.json')
    if not ref.exists() or not (OUT/p).exists():
        return False
    a=read(ref)
    return (a['sha256']==digest(OUT/p) and a['coord']==list(ids) and a['k']==k and
            a['protocol']==PROTOCOL and a['decoder']==digest(__file__) and
            a['model']==read(ENVFILE)['params'][k]['param'] and a['complete'])

def views(x):
    return np.stack([d4(x,v) for v in range(8)],axis=1).astype('f')

def verify_graph(g,k,x):
    # Every smoke root, nonzero physical starts and all views, matched batch 128.
    y=views(x).reshape(-1,100,2)
    forcheck=np.arange(BS)//4*8+(np.arange(BS)%4)*2+(np.arange(BS)//4)%2
    sub=y[forcheck]
    starts=(np.arange(BS)*37)%100
    ix=np.arange(BS)
    xx,ss=nw.tensor(sub),nw.tensor(starts)
    ref=nw.rollout(k,nw.finish(k,nw.encode(k,xx)[0]),ss)
    official=vendor(xx,ss,k)
    eager,_=greedy(k,xx,ss,nw.tensor(ix),True)
    same=bool(torch.equal(eager,ref))
    assert same
    # Check shared encoder against 128 independent inputs on identical physical graphs.
    diffs=[]
    for j in range(0,BS,len(g.x)):
        ids=ix%len(g.x)
        a=y[j:j+len(g.x)]
        if len(a)<len(g.x):
            a=y[:len(g.x)]
        t,gaps=g(a,starts,ids)
        full=nw.rollout(k,nw.finish(k,nw.encode(k,nw.tensor(a[ids]))[0]),ss)
        diffs.append(int((full!=t).any(1).sum().item()))
        if len(diffs)>=2:
            break
    bad=(official!=ref).any(1)
    npz(f'audit/smoke_reference_{k}.npz',coordinates=sub,starts=starts,reference=nw.array(ref),
        vendor=nw.array(official),eager=nw.array(eager),shared=nw.array(t),repeated=nw.array(full),gaps=nw.array(gaps))
    assert not any(diffs) and not bad.any(),(k,diffs,bad.sum().item())
    return dict(vendor_errors=int(bad.sum().item()),shared_errors=diffs,n_reference=len(xx),eager=same)

def run_block(g,k,x):
    y=views(x).reshape(-1,100,2)
    # Three consecutive encodings suffice for 128 consecutive starts.
    all_t=[];all_g=[]
    for j in range(0,len(y)*100,BS):
        ix=np.arange(j,j+BS)
        off=j//100
        sub=y[np.minimum(off+np.arange(3),len(y)-1)]
        t,a=g(sub,ix%100,ix//100-off)
        all_t.append(t.clone())
        all_g.append(a.clone())
    t=nw.array(torch.cat(all_t)).reshape(8,8,100,100)
    gap=nw.array(torch.cat(all_g)).reshape(8,8,100,98)
    assert np.isfinite(gap).all()
    starts=np.broadcast_to(np.arange(100),(8,100))
    c=np.stack([prices(a,b,starts) for a,b in zip(x,t)])
    near=np.argwhere(gap<1e-5)
    return dict(t=t,C=c,near=near,gaps=gap[tuple(near.T)],min_margin=gap.min(-1))

@torch.inference_mode()
def matrices(phases):
    hw=init()
    roots,x=panel()
    graphs={}
    status={}
    for phase in phases:
        if phase in TEST:
            for name in ['design_lock','fit_lock']:
                p=OUT/(name+'.json')
                assert digest(p)==Path(str(p)+'.sha256').read_text().split()[0]
            assert read('design_lock.json')['code']['inference.py']==digest(__file__)
        subset=roots[roots.phase==phase]
        for block,q in subset.groupby('block',sort=False):
            f,b=q.family.iloc[0],int(q.b.iloc[0])
            for k in 'PL':
                p=block_path(phase,k,b,f)
                if valid(p,q.coord,k):
                    continue
                if k not in graphs:
                    t=time.monotonic()
                    graphs[k]=Graph(k,3,BS,True)
                    print('graph',k,time.monotonic()-t,flush=True)
                    if phase=='smoke':
                        status[k]=verify_graph(graphs[k],k,x[:32])
                        save(f'audit/reference_{k}.json',status[k])
                        print('verified',k,status[k],flush=True)
                start=time.monotonic()
                out=run_block(graphs[k],k,x[q.idx])
                elapsed=time.monotonic()-start
                assert out['C'].shape==(8,8,100) and (out['C']>0).all()
                npz(p,**out,idx=q.idx.to_numpy(),coord=q.coord.to_numpy('U'),model=hw['params'][k],
                    protocol=PROTOCOL,block=block,executed=np.ones((8,8,100),bool))
                record=dict(phase=phase,k=k,block=block,coord=q.coord.tolist(),protocol=PROTOCOL,
                    sha256=digest(OUT/p),model=hw['params'][k],seconds=elapsed,complete=True,decoder=digest(__file__),
                    matrices=[arrhash(c) for c in out['C']],gpu_peak=torch.cuda.max_memory_allocated(),
                    near=len(out['gaps']),ties=int((out['gaps']==0).sum()),time=now())
                save(p.with_suffix('.json'),record)
                print(now(),block,k,round(elapsed,3),record['near'],'peak_MB',record['gpu_peak']//10**6,flush=True)
        if phase=='smoke':
            for k in 'PL':
                rec=[read(p) for p in (OUT/'costs/smoke'/k).glob('*.json')]
                assert len(rec)==4
                if k not in status:
                    status[k]=read(f'audit/reference_{k}.json')
                seconds=sum(a['seconds'] for a in rec)
                status[k].update(tours_s=25600/seconds,estimate_seconds=seconds*44,
                    peak_bytes=max(a['gpu_peak'] for a in rec),estimate_bytes=sum(p.stat().st_size for p in (OUT/'costs/smoke'/k).glob('*.npz'))*44)
            save('audit/smoke.json',status)
    for ad in nw.adapters.values():
        ad.verify_unchanged()
if __name__=='__main__':
    import sys
    matrices(sys.argv[1:])

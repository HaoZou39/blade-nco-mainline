from .state import *
from .jobs import output,batch
from . import exact
def setup(tag):
    global X,L,T,S,M,TAG
    TAG=tag;check(tag);init()
    a=inputs(tag);X=a['x'];L=a['lab'];M=meta(tag)
    z={k:load(R/tag/f'native_{k}.npz') for k in 'LP'}
    T={k:v['t'] for k,v in z.items()};S={k:v['score'] for k,v in z.items()}
    tailinfo(distance(X[0]),T['L'][0,:95]);four(distance(X[0]),L[0,0],T['L'][0,:95],T['L'][0,95:])
def run(i):
    d=distance(X[i]);l=L[i,0];o=vp(d,[0]);v=length(d,o)
    assert np.array_equal(d,exact.dist(X[i]))
    out=dict(i=i,opt=v,w=o,digest=hash_arr(d),identity=M.coord[i])
    for k in 'LP':
        t=T[k][i]
        vline=step_trace(d,t,o,full=True)
        assert length(d,t)-v==np.diff(vline['V']).sum()
        part=component(d,l,[0],o,t)
        out[k]=dict(track=vline,comp=part,key=qkey(M.coord[i],t,hash_arr(l),['V7allopt',hash_arr(d),'with_closing'],k))
    return out
def loadline(tag,i,k):
    z=read(output(tag,'lines',i))[k];q=z['track']
    return q,z['comp']
def main(tag,count=None):
    setup(tag)
    batch(tag,'lines',run,range(len(X) if count is None else count))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)

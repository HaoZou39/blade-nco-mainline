"""CPU tests including saved official and CUDA smoke witnesses."""
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from pomo_lehd_interpretability.gpf9.base import *
from pomo_lehd_interpretability.gpf9.scoring import *
from pomo_lehd_interpretability.gpf9.statistics import (summarize,permutation,bootstrap_rho,
    replicate_weights,draw_plan,block_ranks)
from pomo_lehd_interpretability.gpf9.panels import extract,panel
from pomo_lehd_interpretability.gpf9.audit import old_start

def exhaustive(c,v,t):
    return np.mean([c[np.ix_(rows,cols)].min() for rows in combinations(range(c.shape[0]),v)
                    for cols in combinations(range(c.shape[1]),t)])

@pytest.mark.parametrize('c',[np.ones((3,5)),np.arange(15).reshape(3,5)%4,
    np.array([[10,3,4,1,4],[3,7,5,4,6],[9,1,1,1,1]])])
def test_all_subsets(c):
    for v in range(1,4):
        for t in range(1,6):
            exact=exhaustive(c,v,t)
            assert expected(c,v,t)==pytest.approx(exact,rel=1e-10)
            assert expected(c[::-1,::-1],v,t)==pytest.approx(exact,rel=1e-10)
            if t>=2:
                y=np.mean([c[0,[0,*z]].min() for z in combinations(range(1,5),t-1)])
                assert fixed0(c[0],t)==pytest.approx(y,rel=1e-10)

def test_contrasts():
    assert contrast(2,3)>0 and contrast(3,2)<0 and contrast(2,2)==0
    x=np.array([1.,-1.])
    assert summarize(x,np.array([1,0]))['W']==.5
    assert summarize(x,np.array([1,0]))['U']==.5
    assert summarize(x,np.array([1,1]))['U']==0
    assert summarize(x,np.array([0,1]))['U']==-.5
    assert (win(x[:1])['W']+win(x[1:])['W'])/2==0<win(x)['W']

def test_starts_distance():
    y=np.array([[0.,0.],[3.,0.],[0.,4.]],'f')
    assert prices(y,np.array([[0,1,2]]),np.array([0]))[0]==12000000
    for wrong in ([[0,0,2]],[[1,0,2]]):
        with pytest.raises(AssertionError):
            prices(y,np.array(wrong),np.array([0]))
    for v in range(8):
        np.testing.assert_array_equal(distance(d4(y,v)),distance(y))
    s=old_start('confirm',5)
    assert len(s)==108 and s[0]==s[100]==0 and np.array_equal(np.sort(s[:100]),np.arange(100))

def test_synchronous_blocks():
    plan=draw_plan('confirm9',16,80)
    assert np.array_equal(plan,draw_plan('confirm9',16,80))
    assert not np.array_equal(plan,draw_plan('replica9',16,80))
    w=np.repeat(replicate_weights(plan[0]),8,axis=1)
    x=np.arange(128)%13
    y=np.arange(128)%7
    truth=[]
    for z in plan[0]:
        ix=(z[:,None]*8+np.arange(8)).ravel()
        truth.append(rho(x[ix],y[ix]))
    np.testing.assert_allclose(bootstrap_rho(x,y,w),truth,atol=1e-12)
    r,n=block_ranks(pd.DataFrame({'pred_GP':np.ones(128),'D':x}),'GP')
    assert n==16 and (r==0).all()

def test_paired_shuffle():
    from pomo_lehd_interpretability.gpf9.statistics import shuffled_choices
    g=rng('test')
    x=g.normal(size=(3,8,2))
    p=g.random((2000,3,8)).argsort(2)
    q=(x@np.array([1.,-2.])>0).astype(int)
    got=shuffled_choices(q,p)
    assert np.array_equal(got,(x[np.arange(3)[None,:,None],p]@np.array([1.,-2.])>0))
    assert np.all(got.sum(2)==q.sum(1))
    a,b=permutation(pd.DataFrame({'q_GP':q.ravel(),'D':g.normal(size=24)}),p)
    assert abs(a.mean()-b.mean())<.02

def test_whitelist_and_no_refit():
    d=pd.DataFrame({'phase':['dev9']*4,'k':['P']*4,'GP_P':[1,2,3,4],
                   'GP_P100':[3.]*4,'D':[3.,2.,1.,-1.],'S':[1.,1.,1.,1.]})
    m=linear(d,'P',PRIMARY['P'])
    assert m['features']==['GP_P']
    p=predict(d,'P',m)
    np.testing.assert_allclose(p,m['raw_intercept']+d[m['features']].values@m['raw_coef'])
    np.testing.assert_array_equal(p,predict(d[['GP_P']],'P',m))
    with pytest.raises(AssertionError):
        linear(d,'P',['S'])
    for phase in TEST:
        with pytest.raises(AssertionError):
            linear(d.assign(phase=phase),'P',PRIMARY['P'])
    assert np.array_equal(choose(np.array([0,1,-1]),'B'),[False,True,False])
    u=linear(d.assign(GP_P=1.),'P',PRIMARY['P'])
    assert not u['features'] and np.all(predict(d,'P',u)==d.D.mean())

def test_inputs_and_features():
    roots,x=panel()
    assert all(roots[c].is_unique for c in ['coord','seed','canonical','symmetry','root'])
    assert roots.groupby('block').size().eq(8).all()
    assert roots.groupby('block').phase.nunique().eq(1).all()
    z=load('panels/full.npz')['f'][-len(x):]
    assert np.ptp(evaluate('L100',z))==0
    for k in 'PL':
        i=ACTIVE[k]
        v=np.stack([extract(a,k) for a in x[:16]])
        np.testing.assert_allclose(v[:,i],z[:16,i],atol=1e-10,rtol=0)
        np.testing.assert_allclose(evaluate(k,v),evaluate(k,z[:16]),atol=1e-10,rtol=0)

@pytest.mark.parametrize('k',['P','L'])
def test_official_smoke(k):
    z=load(f'audit/smoke_reference_{k}.npz')
    assert (z['vendor']==z['reference']).all() and (z['reference']==z['eager']).all()
    assert (z['shared']==z['repeated']).all() and (z['vendor'][:,0]==z['starts']).all()
    q=inputs('smoke')
    a,p=matrices('smoke',k,q,verify_tours=True)
    b,m=matrices('smoke',k,q)
    assert p==m and len(p)==32 and np.array_equal(a,b)
    c=load(p[0])['C'][0]
    for _ in range(50):
        v,s=rng('test',_).integers([8,100])
        assert c[v,:][s]==c[:,s][v]

def test_resume_receipts(tmp_path,monkeypatch):
    from pomo_lehd_interpretability.gpf9 import inference as inf
    p=Path('test.npz')
    import hashlib
    monkeypatch.setattr(inf,'OUT',tmp_path)
    (tmp_path/p).write_bytes(b'incomplete')
    assert not inf.valid(p,['id'],'P')
    receipt=dict(sha256=digest(tmp_path/p),coord=['id'],k='P',protocol=PROTOCOL,model=read(ENVFILE)['params']['P']['param'],
                 decoder=digest(inf.__file__),complete=True)
    (tmp_path/'test.json').write_bytes(dump(receipt))
    completed=[]
    for i in range(2):
        if not inf.valid(p,['id'],'P'):
            completed.append(i)
    assert not completed
    assert not inf.valid(p,['changed'],'P')
    (tmp_path/p).write_bytes(b'changed')
    assert not inf.valid(p,['id'],'P')

def test_timing_frontier():
    from pomo_lehd_interpretability.gpf9.timing import frontier,allocation
    pt=dict(a=(1.,10.),b=(2.,9.5),c=(3.,8.),d=(4.,11.))
    t=frontier(pt,2.)
    assert t['best']=='b' and t['front']==['a','c'] and t['match']['p_right']==.5
    assert frontier(pt,.5)['match'] is None
    m=allocation('confirm9','L',8,8,t['match'])
    assert np.mean(m=='c')==.5

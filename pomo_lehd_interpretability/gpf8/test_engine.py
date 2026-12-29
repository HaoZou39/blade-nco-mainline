from .paired import *
from .design import prep,artificial
if __name__=='__main__':
    prep('pilot')
    obs=[z for z in artificial('pilot') if z['m']==8][:34]
    init()
    with torch.inference_mode():
        for k in 'LP':
            for view in [0,1,'order','perm','dbl']:
                E=Engine(k,obs,view=view if view!='dbl' else 0,dbl=view=='dbl')
                print(k,view,E.audit(),E.raw.shape,E.z.shape)
                s=one(array(E.x.float()),k,array(E.p),'one')
                print(abs(np.take_along_axis(s,array(E.u),1)-array(E.base)).max())
    from .edit import intervention
    with torch.inference_mode():
        for k in 'LP':
            E=Engine(k,obs);d=E.z[0].numel();z=E.cpu(E.z)
            donors={h['pid']:v for h,v in zip(obs,z)}
            rows={h['pid']:{q:obs[(i+3)%len(obs)]['pid'] if q!='neutral' else [obs[(i+1)%len(obs)]['pid']] for q in ['neutral','donor','same','wrong','other','shuffle','alternate']} for i,h in enumerate(obs)}
            cfg=dict(cap=1.,axis=np.ones(d),pca=np.eye(d)[:10],gs=np.ones(13),coef=np.zeros((d,13)),bias=np.zeros(d))
            y,v=intervention(E,obs,donors,cfg,rows,{})
            print('edits',k,len(y),len(v))

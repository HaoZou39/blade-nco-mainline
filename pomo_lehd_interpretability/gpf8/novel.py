"""Previously unseen generators for V7. No historical public panel is involved."""
import numpy as np
OOD=['broken_spiral','perturbed_weave','triangular_void','varying_width_corridor','concentric_arcs','tilted_comb']
def ood(b,g,n):
    if b==0:
        t=np.sort(g.uniform(.2,4.1*np.pi,n));w=g.uniform(.12,.2)+t/15
        z=np.c_[w*np.cos(t),w*np.sin(t)]+g.normal(0,.035,(n,2))
    elif b==1:
        u=g.uniform(0,1,n);a=g.choice([-1,1],n)
        z=np.c_[u,a*.22*np.sin(2.7*np.pi*u)+g.normal(0,.037,n)]
    elif b==2:
        a=g.uniform(0,2*np.pi,n);r=g.uniform(.58,1.,n)*(1.+.32*np.sin(3*a))
        z=np.c_[r*np.cos(a),r*np.sin(a)]
    elif b==4:
        a=g.uniform(0,5.6,n);r=g.choice([.25,.58,.91],n)+g.normal(0,.013,n)
        z=np.c_[r*np.cos(a),r*np.sin(a)]
    elif b==5:
        y=g.random(n);u=g.choice(np.linspace(.08,.92,6),n)+g.normal(0,.011,n);u[:15]=g.random(15);y[:15]*=.035
        z=np.c_[u+.28*y,y]
    else:
        u=g.uniform(0,1,n);u[:n//2]*=.27;u[n//2:]=.64+u[n//2:]*.36;g.shuffle(u)
        z=np.c_[u+g.normal(0,.025,n),.4*u+g.normal(size=n)*(.04+.12*u)]
    a=g.uniform(0,2*np.pi);z=z@[[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]
    z=z[g.permutation(n)];z-=z.min(0)
    return (z/z.max()).astype('f')

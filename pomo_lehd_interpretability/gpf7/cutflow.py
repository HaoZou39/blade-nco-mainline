# Adapted from read-only gpf6/cutflow.py for the separate V7 workspace.
"""Exact projected two-tour optimization for X by generation of valid residual cut inequalities.
Both actual cycles are required to be connected. No fractional separation step is used as a certificate.
"""
from .oracle import *
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csc_matrix,vstack
from scipy.sparse.csgraph import connected_components
@njit(cache=True)
def cutsets(mat,s,one=False):
    # Separate cuts with capacity below 2. Exactness of separation is not required: all
    # generated cuts are valid, and successful final integer solutions pass both checks.
    n=len(mat);out=np.zeros((n,n),np.bool_);m=0
    q=np.empty(n,dtype=np.int32);parent=np.empty(n,dtype=np.int32)
    for bi in range(1,n):
        t=(s+bi)%n
        if one and bi>1:break
        flow=mat.copy();val=0.
        for _ in range(n*3):
            q[0]=s;parent[:]=-1;parent[s]=s
            a,b=0,1
            while a<b and parent[t]<0:
                i=q[a];a+=1
                for j in range(n):
                    if flow[i,j]>1.e-7 and parent[j]==-1:
                        q[b]=j;b+=1;parent[j]=i
            if parent[t]<0:
                for j in range(n):out[m,j]=parent[j]>=0
                m+=1;break
            f=2.-val;j=t
            while j!=s:
                i=parent[j];f=min(f,flow[i,j]);j=i
            val+=f
            if val>=2.-1.e-6:break
            j=t
            while j!=s:
                i=parent[j];flow[i,j]-=f;flow[j,i]+=f;j=i
    return out[:m]

import pandas as pd,numpy as np
from collections import defaultdict
L7='/mnt/project-files/study/07-dspcbsd/logs/';bx=['x1','y1','x2','y2'];S=pd.read_csv('r2/splits.csv',dtype=str).set_index('image').part;L=pd.read_pickle('r2/lab.pkl');N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"];L['c']=L.cls.map(N.index);L['p']=L.image.map(S)
def ov(p,Q):
    X=np.clip(np.minimum(p[2],Q[:,2])-np.maximum(p[0],Q[:,0]),0,None)*np.clip(np.minimum(p[3],Q[:,3])-np.maximum(p[1],Q[:,1]),0,None);a=(p[2]-p[0])*(p[3]-p[1]);b=np.maximum((Q[:,2]-Q[:,0])*(Q[:,3]-Q[:,1]),1e-6);return X/(a+b-X),X/a,X/b
def rule(c,f,b,t,tau):
    keep=[i for i in range(len(f)) if f[i]>=t];out=[]
    for i in keep:
        if tau is not None:
            j=[k for k in range(len(f)) if k!=i and c[k]==c[i] and f[k]>=tau]
            if j:
                iu,_,z=ov(b[i],b[j]);ins=[j[m] for m in np.argsort(-f[j]) if z[m]>=.7 and iu[m]<.5];sel=[]
                for k in ins:
                    if all(ov(b[k],b[[s]])[0][0]<.1 for s in sel): sel.append(k)
                if len(sel)>=2: out+=sel;continue
        out.append(i)
    return sorted(set(out),key=lambda i:-f[i])
def score(P,part,t,tau):
    G={i:(g.c.values,g[bx].values) for i,g in L[L.p==part].groupby('image')};tp=n=0;nd=sum(len(v[0]) for v in G.values())
    for im,q in P[P.part==part].groupby('image'):
        if q.conf.max()<t: continue
        q=q[q.conf>=min(t,tau or 1)];c,f,b=q.cls.values,q.conf.values,q[bx].values.astype(float);o=rule(c,f,b,t,tau);n+=len(o);gc,gb=G.get(im,(np.array([]),np.zeros((0,4))));u=np.zeros(len(gc),bool)
        for i in o:
            if not len(gc): continue
            v=np.where((gc==c[i])&~u,ov(b[i],gb)[0],-1)
            if v.max()>=.5: u[v.argmax()]=True;tp+=1
    return tp/nd*100,tp/n*100
for s,t in((42,.49),(43,.44)):
    P=pd.read_csv(f'r2/preds_claude_s{s}.csv.gz');P=P[P.conf>=.05]
    for tau in(None,.3,.2,.15,.1): print(s,tau,'hold R/P %.1f %.1f'%score(P,'hold',t,tau),'val %.1f %.1f'%score(P,'val',t,tau))

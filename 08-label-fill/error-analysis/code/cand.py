import pickle,numpy as np,pandas as pd
g,R,j=pickle.load(open('r2/R.pkl','rb'));N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"]
bx=['x1','y1','x2','y2']
def ov(p,Q):
    w=np.clip(np.minimum(p[2],Q[:,2])-np.maximum(p[0],Q[:,0]),0,None);h=np.clip(np.minimum(p[3],Q[:,3])-np.maximum(p[1],Q[:,1]),0,None);I=w*h
    a=(p[2]-p[0])*(p[3]-p[1]);b=(Q[:,2]-Q[:,0])*(Q[:,3]-Q[:,1]);return I/(a+b-I),I/np.minimum(a,b)
G={i:q[bx].values for i,q in g.groupby('image')};J={i:q for i,q in j.groupby('image')}
def cand(P,t):
    out=[]
    for im,q in P[(P.conf>=t)&(P.cls!=5)].groupby('image'):
        u=[]
        for r in q.sort_values('conf',ascending=False).itertuples():
            p=np.array([r.x1,r.y1,r.x2,r.y2]);a,b=ov(p,G[im])
            if a.max()>=.1 or b.max()>=.3: continue
            if u:
                a,b=ov(p,np.array(u))
                if a.max()>=.1 or b.max()>=.3: continue
            u.append(p);v='unseen'
            if im in J:
                a=ov(p,J[im][bx].values.astype(float))[0]
                if a.max()>=.5: v=J[im].verdict.iloc[a.argmax()]
            out.append((im,N[r.cls],r.conf,*p,v))
    return pd.DataFrame(out,columns=['image','cls','conf',*bx,'v'])
C={}
for t in(.25,.35):
    for k,(got,P) in R.items():
        c=cand(P,t);C[k,t]=c;print(t,k,len(c),c.v.value_counts().to_dict())
def covered(a,b):
    H={i:q[bx].values for i,q in b.groupby('image')};return np.array([r.image in H and max(ov(np.array([r.x1,r.y1,r.x2,r.y2]),H[r.image])[0].max(),0)>=.3 for r in a.itertuples()])
for a in('model','claude'):
    for s in(42,43):
        for t in(.25,.35):
            c=C[(a,s),t];old=pd.concat([C[('base',42),.25],C[('base',43),.25]]);n=c[~covered(c,old)];print(a,s,t,'new vs both base@.25:',len(n),n.v.value_counts().to_dict(),n.cls.value_counts().head(4).to_dict())
b=C[('base',43),.35];c=C[('base',42),.35];old=C[('base',42),.25];n=b[~covered(b,old)];print('seed noise base43@.35 not in base42@.25',len(n),n.v.value_counts().to_dict())
for s,o in((43,42),(42,43)):
    c=C[('claude',s),.35];n=c[~covered(c,C[('base',s),.25])];print('claude',s,'vs same-seed base only',len(n),n.v.value_counts().to_dict())
pickle.dump(C,open('r2/C.pkl','wb'))

import pandas as pd,numpy as np
from collections import defaultdict
L=pd.read_pickle('r2/lab.pkl');bx=['x1','y1','x2','y2']
# hash by box size pairs: images sharing >=2 boxes with same cls & w,h within 2.5px and same translation
H=defaultdict(list);I={}
for im,g in L.groupby('image'):
    I[im]=(g.cls.values,g[bx].values,g.part.iloc[0])
    if len(g)<3: continue
    for k,(c,b) in enumerate(zip(g.cls,g[bx].values)):
        if b[0]<=1 or b[1]<=1 or b[2]>=225 or b[3]>=225: continue
        H[c,int((b[2]-b[0])//4),int((b[3]-b[1])//4)].append((im,k,b))
cand=defaultdict(lambda:defaultdict(int))
for v in H.values():
    if len(v)>400: v=v[:400]
    for i in range(len(v)):
        for j in range(i):
            if v[i][0]!=v[j][0]:
                d=v[i][2]-v[j][2];cand[tuple(sorted((v[i][0],v[j][0])))][(int(round(np.sign(1 if v[i][0]>v[j][0] else -1)*d[0]/4)),int(round(np.sign(1 if v[i][0]>v[j][0] else -1)*d[1]/4)))]+=1
P=[(k,max(v,key=v.get),max(v.values())) for k,v in cand.items() if max(v.values())>=3]
print('pairs with >=3 aligned boxes',len(P));rows=[]
def ov(p,Q):
    X=np.clip(np.minimum(p[2],Q[:,2])-np.maximum(p[0],Q[:,0]),0,None)*np.clip(np.minimum(p[3],Q[:,3])-np.maximum(p[1],Q[:,1]),0,None);a=(p[2]-p[0])*(p[3]-p[1]);b=(Q[:,2]-Q[:,0])*(Q[:,3]-Q[:,1]);return X/(a+b-X),X/a,X/b
for (a,b),t,n in P:
    ca,A,pa=I[a];cb,Bb,pb=I[b];s=np.array([t[0]*4,t[1]*4]*2)   # b - a shift
    A2=A+s;m=sum(1 for k in range(len(A2)) if (ov(A2[k],Bb)[0][cb==ca[k]]>=.5).any());
    mer=0
    for X,cx,Y,cy in((A2,ca,Bb,cb),(Bb,cb,A2,ca)):
        for k in range(len(X)):
            q=cy==cx[k];
            if q.sum()>=2 and (ov(X[k],Y[q])[2]>=.7).sum()>=2: mer+=1
    rows.append((a,b,pa,pb,len(A),len(Bb),n,m,mer))
D=pd.DataFrame(rows,columns=['a','b','pa','pb','na','nb','aligned','match','merge']);D=D[D.match>=3].sort_values('match',ascending=False);print(len(D),D.merge.sum() if False else (D['merge']>0).sum());print(pd.crosstab(D.pa,D.pb));print(D.head(12).to_string());print(D[D['merge']>0].head(30).to_string());D.to_csv('r2/dup.csv')

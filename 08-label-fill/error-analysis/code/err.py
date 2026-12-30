import pickle,numpy as np,pandas as pd
g,R,j=pickle.load(open('r2/R.pkl','rb'));N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"]
S=pd.read_csv('r2/summary.csv').set_index('run');L7='/mnt/project-files/study/07-dspcbsd/logs/'
thr={('base',s):float(pd.read_csv(L7+f'row_rfdetr_s{s}.csv').threshold[0]) for s in(42,43)}|{(a,s):float(S.threshold[f'{a}_s{s}']) for a in('model','claude') for s in(42,43)}
E=pd.read_csv('/mnt/project-files/study/07-dspcbsd/error-analysis/pc-csv/all_defects.csv');k=['image','cls','x1','y1','x2','y2']
B=g.merge(E.drop(columns=['id','why_s42','why_s43']),on=k,how='left',validate='1:1');assert len(B)==4092 and B['size'].notna().all()
B['c']=B.cls.map(N.index);B['several']=~B.main
def iou(p,Q):
    w=np.clip(np.minimum(p[2],Q[:,2])-np.maximum(p[0],Q[:,0]),0,None);h=np.clip(np.minimum(p[3],Q[:,3])-np.maximum(p[1],Q[:,1]),0,None);I=w*h
    a=(p[2]-p[0])*(p[3]-p[1]);b=(Q[:,2]-Q[:,0])*(Q[:,3]-Q[:,1]);return I/(a+b-I),I/np.minimum(a,b)
def fp25(P):
    w=P[~P.hit&~P.ver.isin(['missing','unclear'])];return np.nextafter(np.sort(w.conf.values)[::-1][int(25*2051/100)],1)
def why(key,t):
    got,P=R[key];G={i:q for i,q in P[P.conf>=.01].groupby('image')};out=[];det=[]
    for r in B.itertuples():
        q=G.get(r.image);hit=got[r.Index]>=t
        p=np.array([r.x1,r.y1,r.x2,r.y2])
        if hit: out.append('hit');det.append(('',0,0,0));continue
        if q is None: out.append('nothing');det.append(('',0,0,0));continue
        Q=q[['x1','y1','x2','y2']].values;v,m=iou(p,Q);cf=q.conf.values;c=q.cls.values;up=cf>=t;same=c==r.c
        o=up&~same&(v>=.5);bx=up&same&(v>=.1);low=~up&same&(v>=.5)
        sm=cf[same&(v>=.5)&~q.hit.values].max(initial=0);sm=max(sm,got[r.Index])
        if o.any(): out.append('wrong_type');det.append((N[c[np.where(o,cf,0).argmax()]],sm,v[o].max(),0))
        elif bx.any(): out.append('box_off');i=np.where(bx,v,0).argmax();det.append(('',sm,v[i],(Q[i,2]-Q[i,0])*(Q[i,3]-Q[i,1])/((p[2]-p[0])*(p[3]-p[1]))))
        elif low.any(): out.append('low_conf');det.append(('',sm,v[low].max(),0))
        else: out.append('nothing');det.append(('',sm,v.max(initial=0),0))
    return out,det
for key in R:
    n=f'{key[0]}{key[1]}';B['why_'+n],d=why(key,thr[key]);B[['said_'+n,'conf_'+n,'v_'+n,'ratio_'+n]]=d
    B['m_'+n]=R[key][0]>=fp25(R[key][1])
B['nm']=B[[c for c in B if c.startswith('m_')]].sum(1)
B.to_pickle('r2/B.pkl')
print((pd.concat({c:B[c].value_counts() for c in B if c.startswith('why_')},axis=1)).to_string())
print('several');print((pd.concat({c:B[B.several][c].value_counts() for c in B if c.startswith('why_')},axis=1)).to_string())
print('nm (matched)',B.nm.value_counts().sort_index().to_dict(),'several',B[B.several].nm.value_counts().sort_index().to_dict())

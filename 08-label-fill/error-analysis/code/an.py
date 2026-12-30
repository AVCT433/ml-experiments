import pandas as pd, numpy as np, pickle
L7='/mnt/project-files/study/07-dspcbsd/logs/'
N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"]
b=pd.read_csv(L7+'boxes_rfdetr_s42.csv'); g0=pd.read_csv('r2/defects_model_s42.csv')
E=pd.read_csv('/mnt/project-files/study/07-dspcbsd/error-analysis/pc-csv/all_defects.csv')
k=['image','cls','x1','y1','x2','y2']; a=E[k].sort_values(k).reset_index(drop=True); c=g0[k].sort_values(k).reset_index(drop=True)
print('GT same as 07 PC file', len(a),len(c),(a.image==c.image).all(),(a.cls==c.cls).all(),np.abs(a[k[2:]]-c[k[2:]]).max().max())
s7=pd.read_csv(L7+'splits.csv',dtype=str);s8=pd.read_csv('r2/splits.csv',dtype=str);print('splits same',s7.merge(s8,on='image').eval('part_x==part_y').all(),len(s7),len(s8))
j=pd.read_csv('dev/judged.csv');j=j[j.part=='val'];J={i:g for i,g in j.groupby('image')}
def iou(p,B):
    w=np.clip(np.minimum(p[2],B[:,2])-np.maximum(p[0],B[:,0]),0,None);h=np.clip(np.minimum(p[3],B[:,3])-np.maximum(p[1],B[:,1]),0,None);I=w*h
    return I/((p[2]-p[0])*(p[3]-p[1])+(B[:,2]-B[:,0])*(B[:,3]-B[:,1])-I)
G={i:(g.cls.map(N.index).values,g[k[2:]].values.astype(float),g.index.values) for i,g in g0.groupby('image')}
def match(path):
    p=pd.read_csv(path);h=p[p.part=='val'];h=h[h.conf>=.01].sort_values('conf',ascending=False,kind='stable')
    got=np.zeros(len(g0));P=[]
    for im,q in h.groupby('image',sort=False):
        c,B,ix=G.get(im,(np.array([]),np.zeros((0,4)),[])) ; free=np.ones(len(c),bool)
        jj=J.get(im)
        for cl,cf,*box in q[['cls','conf','x1','y1','x2','y2']].itertuples(index=False):
            m=free&(c==cl);ok=False;near=0;nc=-1
            if len(c): v=iou(box,B);near=v.max();nc=int(c[v.argmax()])
            if m.any():
                vv=np.where(m,v,-1);t=vv.argmax()
                if vv[t]>=.5: ok=True;free[t]=False;got[ix[t]]=cf
            ver='';jn=-1
            if not ok and jj is not None:
                u=iou(box,jj[k[2:]].values.astype(float))
                if u.max()>=.5: ver=jj.verdict.iloc[u.argmax()];jn=jj.index[u.argmax()]
            P.append((im,cl,cf,*box,ok,near,nc,ver,jn))
    return got,pd.DataFrame(P,columns=['image','cls','conf','x1','y1','x2','y2','hit','near','nc','ver','jn'])
R={}
for s in (42,43):
    R['base',s]=match(L7+f'preds_rfdetr_s{s}.csv.gz')
    for a in('model','claude'): R[a,s]=match(f'r2/preds_{a}_s{s}.csv.gz')
pickle.dump((g0,R,j),open('r2/R.pkl','wb'))

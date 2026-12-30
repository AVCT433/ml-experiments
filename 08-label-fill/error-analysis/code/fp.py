import pickle,numpy as np,pandas as pd
g,R,j=pickle.load(open('R.pkl','rb'));n=pd.read_pickle('new.pkl');c=pd.read_csv('C_all.csv');c=c[c.kind=='new'];n['verd']=c.set_index('idx').verdict
bx=['x1','y1','x2','y2'];J={i:q for i,q in n.groupby('image')};tot=[]
def iou(p,Q):
    w=np.clip(np.minimum(p[2],Q[:,2])-np.maximum(p[0],Q[:,0]),0,None);h=np.clip(np.minimum(p[3],Q[:,3])-np.maximum(p[1],Q[:,1]),0,None);I=w*h;return I/((p[2]-p[0])*(p[3]-p[1])+(Q[:,2]-Q[:,0])*(Q[:,3]-Q[:,1])-I)
for s,t in((42,.49),(43,.44)):
    P=R['claude',s][1];K=P[(P.conf>=t)&~P.hit].copy();o=[]
    for r in K.itertuples():
        if r.near>=.5: o.append('name' if r.nc!=r.cls else 'dup');continue
        if r.near>=.1: o.append('box');continue
        v=r.ver
        if v=='' and r.image in J:
            u=iou(np.array([r.x1,r.y1,r.x2,r.y2]),J[r.image][bx].values)
            if u.max()>=.3: v=J[r.image].verd.iloc[u.argmax()]
        o.append('bg_'+(v or ('unseen_hole' if r.cls==5 else 'unseen')))
    tot.append(pd.Series(o).value_counts())
f=pd.concat(tot,axis=1).fillna(0).mean(axis=1);print(f,f.sum(),(f/f.sum()*100).round(1))

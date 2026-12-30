import pandas as pd,numpy as np
N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"]
L=pd.read_csv('r2/labels.csv',dtype={'image':str});S=pd.read_csv('r2/splits.csv',dtype=str);L['Z']=226.
L['x1']=(L.cx-L.w/2)*226;L['x2']=(L.cx+L.w/2)*226;L['y1']=(L.cy-L.h/2)*226;L['y2']=(L.cy+L.h/2)*226;L['cls']=L.cls.map(lambda i:N[i])
print(L.part.value_counts().to_dict(),L.image.nunique())
r=[];nest=[]
for (im,c),g in L.groupby(['image','cls']):
    b=g[['x1','y1','x2','y2']].values;n=len(b)
    if n==1: r.append((g.index[0],im,c,1,np.inf,0,0));continue
    for i in range(n):
        o=np.delete(b,i,0);dx=np.maximum(np.maximum(o[:,0]-b[i,2],b[i,0]-o[:,2]),0);dy=np.maximum(np.maximum(o[:,1]-b[i,3],b[i,1]-o[:,3]),0);d=np.hypot(dx,dy)
        I=np.clip(np.minimum(o[:,2],b[i,2])-np.maximum(o[:,0],b[i,0]),0,None)*np.clip(np.minimum(o[:,3],b[i,3])-np.maximum(o[:,1],b[i,1]),0,None);A=(b[i,2]-b[i,0])*(b[i,3]-b[i,1])
        r.append((g.index[i],im,c,n,d.min(),(I/A).max(),(I/((o[:,2]-o[:,0])*(o[:,3]-o[:,1]))).max()))
D=pd.DataFrame(r,columns=['i','image','cls','n','gap','inside','holds']).set_index('i');D['part']=L.part
t=D[D.part=='train'];print(len(t))
q=t.groupby('cls').agg(labels=('n','size'),same_kind_in_photo=('n',lambda x:(x>1).mean()),touch=('gap',lambda x:(x==0).mean()),le3=('gap',lambda x:(x<=3).mean()),le5=('gap',lambda x:(x<=5).mean()),le10=('gap',lambda x:(x<=10).mean()),inside80=('inside',lambda x:(x>=.8).mean()),n_inside=('inside',lambda x:(x>=.8).sum()));print(q.round(3).to_string())
print('all',(t.gap==0).mean(),(t.gap<=5).mean(),(t.inside>=.8).sum(),t[t.inside>=.8].image.nunique());D.to_pickle('r2/labgap.pkl');L.to_pickle('r2/lab.pkl')

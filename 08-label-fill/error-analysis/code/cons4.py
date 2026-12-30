import pandas as pd,numpy as np,pickle
B=pd.read_pickle('B2.pkl');O=pickle.load(open('grp2.pkl','rb'));lg=pd.read_pickle('labgap.pkl')
# same-type nearest neighbour (box gap) for all test defects
bx=['x1','y1','x2','y2'];ng=pd.Series(np.inf,index=B.index)
for _,g in B.groupby(['image','cls']):
    v=g[bx].values
    if len(v)<2: continue
    for i in range(len(v)):
        o=np.delete(v,i,0);d=np.hypot(np.maximum(np.maximum(o[:,0]-v[i,2],v[i,0]-o[:,2]),0),np.maximum(np.maximum(o[:,1]-v[i,3],v[i,1]-o[:,3]),0));ng[g.index[i]]=d.min()
B['ng']=ng
for c in('mousebite','spur','conductor_foreign','scratch','open','short','base_foreign','spurious_copper'):
    r=[]
    for lo,hi in((-1,10),(10,30),(30,1e9)):
        m=(B.cls==c)&(ng>lo)&(ng<=hi);x=[O['claude',s].loc[m[m].index] for s in(42,43)];r.append((int(m.sum()),round(np.mean([q.hit.mean() for q in x])*100),round(np.mean([((~q.hit)&(q.ncov>=2)).mean() for q in x])*100,1)))
    print(c,'n/recall/merged by model: <=10',r[0],'10-30',r[1],'none',r[2])
k=pd.read_csv('scr_key.csv').merge(pd.read_csv('scr_count.csv'),on='no');m=k[k['count']>=2];print('scratch bundles gap<=20',(m.gap_px<=20).sum(),'>20',(m.gap_px>20).sum(),'>30',(m.gap_px>30).sum())
b=B[B.cls=='hole_breakout'];print('hole big',(b['size']>55).sum(),len(b))
A=pd.concat([O['claude',s] for s in(42,43)]);M=A[~A.hit&A.tch];print(pd.crosstab(M.cls,np.select([M.ncov>=2,M.nsm>=2],['A','B2'],'other'),margins=True))
t=lg[lg.part=='train'];print('train with neighbour<=10',t.groupby('cls').gap.apply(lambda x:((x<=10).sum(),round((x<=10).mean(),3))).to_dict())

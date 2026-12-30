import pandas as pd,numpy as np,pickle
k=pd.read_csv('r2/scr_key.csv').merge(pd.read_csv('r2/scr_count.csv'),on='no');B=pd.read_pickle('r2/B2.pkl')
me={2,5,6,8,9,11,15,20,21,24,26,28,29,30,33,34,35};p=pd.read_csv('r2/pieces_key.csv');p=p[p.cls=='scratch'];ic='ix' if 'ix' in p else 'index';p['m']=p.no.isin(me);z=k.merge(p[[ic,'m']],left_on='ix',right_on=ic);print('agree',((z['count']>=2)==z.m).mean(),len(z));print(pd.crosstab(z['count']>=2,z.m))
bb=B[B.cls=='scratch'];ng=[]
for r in k.itertuples():
    o=bb[(bb.image==r.image)&(bb.index!=r.ix)];b=B.loc[r.ix]
    if not len(o): ng.append(np.inf);continue
    dx=np.maximum(np.maximum(o.x1-b.x2,b.x1-o.x2),0);dy=np.maximum(np.maximum(o.y1-b.y2,b.y1-o.y2),0);ng.append(np.hypot(dx,dy).min())
k['ng']=ng;m=k[k['count']>=2];print('multi',len(m),'inner gap >=10',(m.gap_px>=10).sum(),'quant',m.gap_px.describe().round(1).to_dict())
for t in(5,10,15,25): print('labels with separate scratch label within',t,(k.ng<=t).sum(),'photos',k[k.ng<=t].image.nunique(),'| bundles inner gap >=',t,(m.gap_px>=t).sum())
O=pickle.load(open('r2/grp2.pkl','rb'))
for s in(42,43):
    D=O['claude',s];q=k.set_index('ix').join(D[['hit','tch']]);print(s,q.groupby(q['count'].clip(upper=2)).hit.agg(['mean','size']).round(2).to_dict('index'))
    M=D[~D.hit&D.tch];kk=np.select([M.ncov>=2,M.nsm>=2,M.nsm==1],['A','B2','B1'],'C');print(s,pd.crosstab(M.cls,kk).assign(all=lambda d:d.sum(1)).sort_values('all',ascending=False).to_string())
allsc=B[B.cls=='scratch'];print(len(allsc))

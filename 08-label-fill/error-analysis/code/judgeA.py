import pandas as pd
W=[2,3,5,7,8,9,13,15,16,17,20,21,26,28,31,34,36,37,38,101,103,104,105,106,109,110,113,115,117,119,120]
T=[10,11,18,22,25,27,30,40,102,111,114]+[i for i in range(71,101) if i not in(87,88)]
G=[1,4,6,12,19,32,39,107,108,116,118]+list(range(41,71));L=[14,24,29,87,88,112];C=[23,33,35]
d={**{i:'small_or_faint' for i in W},**{i:'name_arguable' for i in T},**{i:'grouping_or_extent' for i in G},**{i:'label_odd' for i in L},**{i:'clear_but_missed' for i in C}}
assert len(W+T+G+L+C)==120==len(d);k=pd.read_csv('keyA.csv');k['reason']=k.no.map(d);k.to_csv('A_all.csv',index=False)
t=pd.crosstab(k.grp,k.reason);print(t);w={'miss_low_conf':462,'miss_box_off':188.5,'miss_wrong_type':120.5,'miss_nothing':37};p=t.div(t.sum(1),axis=0).mul(pd.Series(w),axis=0);print((p.sum()/808*100).round(1).to_dict())
import numpy as np
rng=np.random.default_rng(0);B=[]
for _ in range(4000):
    s=0
    for g,n in w.items(): q=k[k.grp==g].reason.values;q=rng.choice(q,len(q));s=s+n*np.array([(q==r).mean() for r in p.columns])
    B.append(s/808*100)
print(dict(zip(p.columns,np.percentile(B,[2.5,97.5],axis=0).T.round(0).tolist())))
b=pd.read_csv('B_verdict.csv').merge(pd.read_csv('keyB.csv'),on='no');a=pd.read_pickle('B2.pkl');b['cls']=b.idx.map(a.cls);print(b[(b.grp=='all6')&(b.see=='clear')&(b.extent=='sharp')&(b.type=='fits')][['no','cls']].groupby('cls').no.apply(list))
print(pd.crosstab([b.grp,b.cls],b.see))

import pandas as pd,numpy as np
B=pd.read_pickle('B2.pkl');S=pd.read_csv('photo_stats.csv',dtype={'image':str});L=pd.read_csv('labels.csv',dtype={'image':str});print(len(S),len(L),L.part.value_counts().to_dict(),L[L.part=='val'].image.nunique())
print(S.describe().round(3).to_string())
S=S.rename(columns=dict(edge='edgy'));M=B.merge(S,on='image');M['area']=M.W*M.H
for solo in(True,False):
  q0=M[(M.n_in_photo==1)==solo]
  for c in('border','edgy','rough','sharp','gap_y','bright','copper'):
    c2='gap_y' if c=='gap_y' else c
    if c=='gap_y': continue
    g=q0.groupby(pd.qcut(q0[c],4,labels=False,duplicates='drop'));print('one defect' if solo else 'several',c,(g.ok.mean()*100).round(1).tolist(),'none6',(g.none6.mean()*100).round(1).tolist(),g.size().tolist())

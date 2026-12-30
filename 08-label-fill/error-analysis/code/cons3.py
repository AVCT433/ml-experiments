import pandas as pd,numpy as np
pd.set_option('display.width',220,'display.max_columns',40)
I=pd.read_csv('cons/I1.csv').merge(pd.read_csv('cons/keyI2.csv')[['no2','no']],on='no',how='left').merge(pd.read_csv('cons/I2_out.csv').add_suffix('2').rename(columns={'no2':'no2'}),on='no2',how='left')
t=I[I.pieces2.notna()];print('I agree multi',((t.pieces>=2)==(t.pieces2>=2)).mean().round(3),len(t),pd.crosstab(t.pieces>=2,t.pieces2>=2).values.tolist())
sure40=t[(t.pieces==1)&(t.sure=='y')];print('sure singles turned multi',(sure40.pieces2>=2).sum(),len(sure40))
I['both']=(I.pieces>=2)&(I.pieces2>=2);I['either']=(I.pieces>=2)|(I.pieces2>=2);I['g']=I[['gap_px','gap_px2']].mean(axis=1)
P=pd.read_csv('cons/keyP.csv').merge(pd.read_csv('cons/P_a.csv'),on='no').merge(pd.read_csv('cons/keyP2.csv')[['no2','no']],on='no',how='left').merge(pd.read_csv('cons/P2_out.csv').add_suffix('2'),on='no2',how='left')
u=P[P.same_part2.notna()];print('P agree same',(u.same_part==u.same_part2).mean().round(3),len(u))
P['g']=P[['gap_px','gap_px2']].mean(axis=1);P['S']=(P.same_part=='y')&(P.same_part2=='y');P['N']=(P.normal_between=='y')&(P.normal_between2=='y')
nI=I.groupby('cls').size();o=[]
for c in nI.index:
    i=I[I.cls==c];s=P[(P.cls==c)&P.S];o.append(dict(cls=c,boxes=len(i),multi_both=i.both.sum(),multi_either=i.either.sum(),gaps_both=sorted(i[i.both].g.round().astype(int)),sep=len(s),sep_gaps=sorted(s.g.round().astype(int)),sep_runon=(~s.N).sum()))
o=pd.DataFrame(o);print(o.to_string())
s=P[(P.cls=='scratch')&P.S];print('scratch',sorted(s.g))
for lo,hi in((0,10),(10,20),(20,30)):
    print(lo,hi,{c:(int(((I.cls==c)&I.both&(I.g>lo-.1)&(I.g<=hi)).sum()),int(((I.cls==c)&I.either&(I.g<=hi)&(I.g>lo-.1)).sum()),int(((P.cls==c)&P.S&(P.g<=hi)&(P.g>lo-.1)).sum())) for c in list(nI.index)+['scratch']})
I.to_csv('cons/I_all.csv',index=False);P.to_csv('cons/P_all.csv',index=False)
print(P[(P.cls=='conductor_foreign')&P.S][['no','image','g','a','b']].sort_values('g').head(14).to_string());print(I[(I.cls=='conductor_foreign')&I.either][['no','idx','pieces','pieces2','g']].sort_values('g').to_string())

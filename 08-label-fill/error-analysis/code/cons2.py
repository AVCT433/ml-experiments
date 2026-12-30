exec(open('cons.py').read().split("cap={'spur'")[0])
def write2(T,pre,cols,rows):
    n=cols*rows;w,h=T[0].size
    for s in range(0,len(T),n):
        S=Image.new('RGB',(cols*(w+10),rows*(h+6)),'#888')
        for i,t in enumerate(T[s:s+n]): S.paste(t,((i%cols)*(w+10),(i//cols)*(h+6)))
        S.save(f'{pre}_{s//n+1:02d}.jpg',quality=90)
    print(pre,len(T),(len(T)-1)//n+1)
I=pd.read_csv('cons/keyI.csv').merge(pd.concat([pd.read_csv(f'cons/I_{k}.csv') for k in 'abc']),on='no');I.to_csv('cons/I1.csv',index=False)
print(I.groupby('cls').agg(n=('no','size'),multi=('pieces',lambda x:(x>=2).sum()),unsure=('sure',lambda x:(x=='n').sum())))
P=pd.read_csv('cons/keyP.csv').merge(pd.read_csv('cons/P_a.csv'),on='no')
S=P[P.same_part=='y'];print(S.groupby('cls').agg(n=('no','size'),n_le5=('gap_px',lambda x:(x<=5).sum()),n_le10=('gap_px',lambda x:(x<=10).sum()),n_le20=('gap_px',lambda x:(x<=20).sum()),med=('gap_px','median')))
print(I[I.pieces>=2].sort_values(['cls','gap_px'])[['no','cls','pieces','gap_px','sure','idx']].to_string());print(S.sort_values(['cls','gap_px'])[['no','cls','gap_px','normal_between','sure','d']].groupby('cls').gap_px.apply(list))
q=pd.concat([I[(I.pieces!=1)|(I.sure=='n')],I[(I.pieces==1)&(I.sure=='y')].sample(40,random_state=2)]).sample(frac=1,random_state=4).reset_index(drop=True);q['no2']=q.index+1;q[['no2','no','idx','cls']].to_csv('cons/keyI2.csv',index=False)
write2([tl(r.no2,r.cls,B.image[r.idx],[bb(B.loc[r.idx])],['#00e060'],z=440) for r in q.itertuples()],'cons/I2',4,3)
p=P[(P.same_part=='y')|(P.sure=='n')].sample(frac=1,random_state=5).reset_index(drop=True);p['no2']=p.index+1;p[['no2','no','cls']].to_csv('cons/keyP2.csv',index=False)
write2([tl(r.no2,r.cls,r.image,[bb(B.loc[r.a]),bb(B.loc[r.b])],['#00e060','#ffe000'],z=440) for r in p.itertuples()],'cons/P2',4,3)

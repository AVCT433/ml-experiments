import pickle,numpy as np,pandas as pd
B=pd.read_pickle('r2/B2.pkl');C=pickle.load(open('r2/C.pkl','rb'));g,R,j=pickle.load(open('r2/R.pkl','rb'));rng=np.random.default_rng(8)
same=B.why_claude42==B.why_claude43;out=[]
def add(q,n,grp):
    q=q.iloc[rng.permutation(len(q))[:n]];out.append(q.assign(grp=grp)[['grp','image']].assign(idx=q.index));print(grp,len(q))
for w,n in(('low_conf',40),('box_off',30),('wrong_type',30),('nothing',30)):
    q=B[same&(B.why_claude42==w)];print('pool',w,len(q));add(q,n,'miss_'+w)
add(B[B.nm==0],70,'none6');add(B[B.nm==6],70,'all6')
exec(open('r2/cand.py').read().split("for a in('model','claude'):\n    for s in(42,43):\n        for t")[0].split('C={}')[0].split("def cand")[0])
def covered(a,b):
    H={i:q[bx].values for i,q in b.groupby('image')};return np.array([r.image in H and ov(np.array([r.x1,r.y1,r.x2,r.y2]),H[r.image])[0].max()>=.3 for r in a.itertuples()])
old=pd.concat([C[('base',42),.25],C[('base',43),.25]]);a,b=C[('claude',42),.25],C[('claude',43),.25];a=a[~covered(a,old)];b=b[~covered(b,old)];b2=b[~covered(b,a)];new=pd.concat([a.assign(s=42),b2.assign(s=43)],ignore_index=True)
new['both']=np.r_[covered(a,b),np.zeros(len(b2),bool)];print('new spots',len(new),new.v.value_counts().to_dict(),'both seeds',new.both.sum());new.to_pickle('r2/new.pkl');out.append(new[['image']].assign(grp='new',idx=new.index))
P=pd.concat(out,ignore_index=True);P.to_csv('r2/picks.csv',index=False);L=sorted(P.image.unique());print('photos',len(L));open('photo_list.txt','w').write('\n'.join(L)+'\n')

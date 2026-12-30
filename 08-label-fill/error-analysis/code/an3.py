import pickle,numpy as np,pandas as pd
exec(open('r2/an2.py').read().split("print('own threshold')")[0])
miss=j[j.verdict=='missing'];jc=miss.cls.map(N.index)
cnt=g.groupby('image').size();multi=(g.image.map(cnt)>1).values
print('test photos multi',(cnt>1).sum(),'defects in multi',multi.sum(),'side',side.sum())
o=[]
for (a,s),(got,P) in R.items():
    for nm,t in(('own',thr[a,s]),('m25',tmatch(P,25,True))):
        F=P[(P.conf>=t)&~P.hit&(P.ver=='missing')];same=F[F.cls==F.jn.map(jc)].jn.nunique();anyc=F.jn.nunique()
        K=P[P.conf>=t];un=K.ver.eq('unclear')&~K.hit
        tp=K.hit.sum()+same
        o.append(dict(a=a,s=s,nm=nm,multi=(got[multi]>=t).mean()*100,single=(got[~multi]>=t).mean()*100,miss_any=anyc/242*100,miss_same=same/242*100,
          side_plus=((got[side]>=t).sum()+same)/(side.sum()+242)*100,all_plus=((got>=t).sum()+same)/(len(g)+242)*100,prec_plus=tp/(len(K))*100,prec_plus_exunc=tp/(len(K)-un.sum())*100))
o=pd.DataFrame(o);print(o.round(1).sort_values(['nm','a','s']).to_string());print(o.groupby(['nm','a']).mean(numeric_only=True).round(1).to_string())
# average precision-like curves with the completed answer key at several FP
for m in(10,15,25,40):
    r={}
    for (a,s),(got,P) in R.items():
        F0=P[~P.hit];ok=(F0.ver=='missing')&(F0.cls==F0.jn.map(jc));w=F0[~ok&(F0.ver!='unclear')];c=np.sort(w.conf.values)[::-1];t=c[int(m*n/100)]
        same=F0[ok&(F0.conf>t)].jn.nunique();r[f'{a}{s}']=round(((got[side]>t).sum()+same)/(side.sum()+242)*100,1)
    print('completed key, fp',m,r)
# threshold sensitivity on hold
for a in('model','claude'):
    for s in(42,43):
        c=pd.read_csv(f'r2/threshold_{a}_s{s}.csv');b=c.f1.max();k=c[c.f1>=b-.005];print(a,s,'thr',c.threshold[c.f1.idxmax()],'F1',round(b,4),'range within .5%p',k.threshold.min(),k.threshold.max())
for s in(42,43):
    c=pd.read_csv(f'/mnt/project-files/study/07-dspcbsd/logs/threshold_rfdetr_s{s}.csv');b=c.f1.max();k=c[c.f1>=b-.005];print('base',s,c.threshold[c.f1.idxmax()],'F1',round(b,4),k.threshold.min(),k.threshold.max())
# common threshold
for t in(.40,.45,.5):print('fixed',t,{f'{a}{s}':(round((got[side]>=t).mean()*100,1),round(((P.conf>=t)&~P.hit&~P.ver.isin(['missing','unclear'])).sum()/n*100,1)) for (a,s),(got,P) in R.items()})
# gained/lost, matched
f={k:R[k][0]>tmatch(R[k][1],25,True) for k in R}
B=f['base',42].astype(int)+f['base',43]
for a in('model','claude'):
    A=f[a,42].astype(int)+f[a,43]; gain=(B==0)&(A==2);lost=(B==2)&(A==0);print(a,'gain',gain.sum(),(gain&side).sum(),'lost',lost.sum(),(lost&side).sum());print(pd.crosstab(g.cls,np.where(gain,'gain',np.where(lost,'lost','-')))[['gain','lost']].T.to_string())
print('both missed base',(B==0).sum(),(side&(B==0)).sum())
A=np.array([f[a,s] for a in('base','model','claude') for s in(42,43)]);print('missed by all six',(~A.any(0)).sum(),(~A.any(0)&side).sum()); print(g[~A.any(0)].cls.value_counts().to_dict())
q=~A.any(0)
for (a,s),(got,P) in list(R.items()): print(a,s,'of all-missed, conf>=.1',(got[q]>=.1).mean().round(2),'none',(got[q]==0).mean().round(2))

import pickle,numpy as np,pandas as pd
g,R,j=pickle.load(open('r2/R.pkl','rb')); n=2051; side=~g.main.values
thr={('base',s):float(pd.read_csv(f'/mnt/project-files/study/07-dspcbsd/logs/row_rfdetr_s{s}.csv').threshold[0]) for s in(42,43)}
S=pd.read_csv('r2/summary.csv').set_index('run')
for a in('model','claude'):
    for s in(42,43): thr[a,s]=S.threshold[f'{a}_s{s}']
N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"]
print('thr',thr)
def tmatch(P,m,ex): 
    w=P[~P.hit&(~P.ver.isin(['missing','unclear']) if ex else True)]; c=np.sort(w.conf.values)[::-1]; q=int(m*n/100); return c[q] if len(c)>q else 0
print('own threshold');rows=[]
for (a,s),(got,P) in R.items():
    t=thr[a,s];ok=got>=t;K=P[P.conf>=t];jx=K.ver.isin(['missing','unclear'])&~K.hit
    assert ok.sum()==K.hit.sum()
    t25=tmatch(P,25,True)
    rows.append(dict(a=a,s=s,t=t,rec=ok.mean(),prec=K.hit.mean(),center=ok[~side].mean(),side=ok[side].mean(),precJ=K.hit.sum()/(len(K)-jx.sum()),fp100=(~K.hit).sum()/n*100,fp100J=((~K.hit)&~jx).sum()/n*100,t25=t25,side25=(got[side]>t25).mean(),cen25=(got[~side]>t25).mean(),all25=(got>t25).mean()))
print(pd.DataFrame(rows).round(4).sort_values(['a','s']).to_string())
for ex in(True,False):
    print('side recall at matched FP/100, excluding judged' if ex else 'raw FP');o=[]
    for m in(10,15,20,25,30,40,50):
        r={'fp':m}
        for (a,s),(got,P) in R.items(): t=tmatch(P,m,ex); r[f'{a}{s}']=(got[side]>t).mean()*100;r[f'all_{a}{s}']=(got>t).mean()*100
        for p in('','all_'):
            for a in('model','claude'): r[p+'d_'+a]=np.mean([r[f'{p}{a}{s}']-r[f'{p}base{s}'] for s in(42,43)])
        o.append(r)
    print(pd.DataFrame(o).round(1).to_string())
# same recall -> FP
print('per class at matched 25: side recall, all recall, mean seeds'); o=[]
for c in N:
    r=dict(cls=c,n=int(((g.cls==c)&side).sum()))
    for a in('base','model','claude'):
        v=[];w=[];f=[]
        for s in(42,43):
            got,P=R[a,s];t=tmatch(P,25,True);m=(g.cls==c).values;v.append((got[m&side]>t).mean()*100);w.append((got[m]>t).mean()*100);K=P[(P.conf>t)&~P.hit&(P.cls==N.index(c))];f.append((~K.ver.isin(['missing','unclear'])).sum())
        r['side_'+a]=np.mean(v);r['s42_'+a]=v[0];r['s43_'+a]=v[1];r['all_'+a]=np.mean(w);r['fp_'+a]=np.mean(f)
    o.append(r)
print(pd.DataFrame(o).round(1).to_string())
# judged spots predicted
print('judged spots found (conf>t), test'); 
for ver in('missing','unclear','not_defect'):
    J=j[j.verdict==ver];o={}
    for (a,s),(got,P) in R.items():
        for nm,t in(('own',thr[a,s]),('m25',tmatch(P,25,True))):
            o[f'{a}{s}_{nm}']=round(P[(P.conf>=t)&(P.jn.isin(J.index))&~P.hit].jn.nunique()/len(J)*100,1)
    print(ver,len(J),o)
# FP kinds at own thr
for (a,s),(got,P) in R.items():
    for nm,t in(('own',thr[a,s]),('m25',tmatch(P,25,True))):
        K=P[(P.conf>=t)&~P.hit];kind=np.where(K.near<.1,'background',np.where(K.near<.5,'loose',np.where(K.nc!=K.cls,'wrongcls','dup')));print(a,s,nm,pd.crosstab(kind,K.ver.replace('','unjudged')).to_dict('index'))
# bootstrap by image
imgs=g.image.unique();ix={i:x for i,x in g.groupby('image').groups.items()};rng=np.random.default_rng(0)
allim=pd.Index(pd.read_csv('r2/splits.csv',dtype=str).query("part=='val'").image);D={k:P.assign(i=allim.get_indexer(P.image)) for k,(got,P) in R.items()};gi=allim.get_indexer(g.image)
def stats(wt,k,m=25):
    P=D[k];w=P[~P.hit&~P.ver.isin(['missing','unclear'])&(P.conf>.05)];o=np.argsort(-w.conf.values);cs=np.cumsum(wt[w.i.values[o]]);q=np.searchsorted(cs,m*n/100,side='right');t=w.conf.values[o][min(q,len(o)-1)]
    got=R[k][0];x=wt[gi]*side;return (x*(got>t)).sum()/x.sum(), (x*(got>=thr[k])).sum()/x.sum()
B=[]
for _ in range(1000):
    wt=np.bincount(rng.integers(0,n,n),minlength=n);v={k:stats(wt,k) for k in D};B.append([np.mean([v[a,s][q]-v[b,s][q] for s in(42,43)])*100 for a,b in(('model','base'),('claude','base'),('claude','model')) for q in(0,1)])
B=np.array(B);print('boot 95% [matched, own]x[model-base, claude-base, claude-model]',np.percentile(B,[2.5,50,97.5],axis=0).round(2))

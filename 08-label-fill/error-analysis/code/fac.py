import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
B=pd.read_pickle('r2/B.pkl');B['w']=B.x2-B.x1;B['h']=B.y2-B.y1;B['ar']=np.maximum(B.w,B.h)/np.minimum(B.w,B.h)
gap=pd.Series(np.inf,B.index)
for i,q in B.groupby('image'):
    Q=q[['x1','y1','x2','y2']].values
    for a,ix in enumerate(q.index):
        o=np.delete(Q,a,0)
        if len(o): dx=np.maximum(0,np.maximum(o[:,0]-Q[a,2],Q[a,0]-o[:,2]));dy=np.maximum(0,np.maximum(o[:,1]-Q[a,3],Q[a,1]-o[:,3]));gap[ix]=np.hypot(dx,dy).min()
B['gap']=gap;S=226
B['edge']=np.minimum(np.minimum(B.x1,B.y1),np.minimum(226-B.x2,226-B.y2))
B['ok']=((B.why_claude42=='hit').astype(int)+(B.why_claude43=='hit'))/2; B['okb']=((B.why_base42=='hit').astype(int)+(B.why_base43=='hit'))/2
B['none6']=B.nm==0;B['all6']=B.nm==6
cuts={'size':[0,10,16,24,32,48,64,400],'diff_fill':[-1,25,40,55,75,100,400],'diff_abs':[-1,10,25,40,60,400],'gap':[-1,0,5,15,40,400,np.inf],'n_in_photo':[0,1,2,3,5,8,99],'edge':[-9,0,1,5,20,300],'ar':[.9,1.3,2,3,5,99],'center_dist':[-1,10,30,60,90,200]}
B['diff_abs']=B.diff_ring.abs()
f=lambda q:pd.Series(dict(n=len(q),recall=q.ok.mean()*100,base=q.okb.mean()*100,none6=q.none6.mean()*100))
for c,b in cuts.items(): print(c);print(B.groupby(pd.cut(B[c],b)).apply(f).round(1).to_string())
for c in('cls','place'): print(B.groupby(c).apply(f).round(1).to_string())
for a in('claude42','claude43'): pass
W=pd.concat([B.why_claude42,B.why_claude43],ignore_index=True);C=pd.concat([B.cls,B.cls],ignore_index=True);t=pd.crosstab(C,W);t['miss']=t.drop(columns='hit').sum(1);print((t/2).to_string());print('totals miss',(t.drop(columns=['hit']).sum()/2).to_dict())
print('median by nm: ');print(B.groupby(np.select([B.none6,B.all6],['none6','all6'],'mixed'))[['size','diff_fill','diff_abs','gap','n_in_photo','ar','edge']].median().to_string())
print('confusions claude both seeds');print(pd.concat([B[B.why_claude42=='wrong_type'][['cls','said_claude42']].set_axis(['t','p'],axis=1),B[B.why_claude43=='wrong_type'][['cls','said_claude43']].set_axis(['t','p'],axis=1)]).apply(lambda r:' <> '.join(sorted(r)),axis=1).value_counts().head(8).to_dict())
r=pd.concat([B[B.why_claude42=='box_off'].ratio_claude42,B[B.why_claude43=='box_off'].ratio_claude43]);print('box_off ratio pred/gt quant',r.quantile([.1,.25,.5,.75,.9]).round(2).to_dict(),'pred smaller<.7',(r<.7).mean(),'>1.4',(r>1.4).mean())
v=pd.concat([B[B.why_claude42=='box_off'].v_claude42,B[B.why_claude43=='box_off'].v_claude43]);print('iou of box_off >=.4',(v>=.4).mean(),'>=.3',(v>=.3).mean())
# low conf : conf distribution
for a in('base42','claude42','claude43'):
    q=B[B['why_'+a]=='low_conf'];print(a,'low conf conf quantiles',q['conf_'+a].quantile([.1,.25,.5,.75,.9]).round(2).to_dict())
# none6 reasons in claude
q=B[B.none6];print('none6 reasons c42/c43',q.why_claude42.value_counts().to_dict(),q.why_claude43.value_counts().to_dict())
# importance
from sklearn.ensemble import GradientBoostingClassifier as GB
from sklearn.model_selection import cross_val_predict,GroupKFold
from sklearn.metrics import roc_auc_score
X=pd.DataFrame(dict(size=B['size'],faint=B.diff_fill,ring=B.diff_abs,gap=B.gap.clip(upper=300),n=B.n_in_photo,ar=B.ar,edge=B.edge.clip(lower=0),center=B.center_dist,copper=B.ring_copper));X=pd.concat([X,pd.get_dummies(B.cls).astype(float)],axis=1)
y=(B.ok<.5).astype(int)*1;y=((B.ok==0)).astype(int)
gk=GroupKFold(5);full=roc_auc_score(y,cross_val_predict(GB(random_state=0),X,y,groups=B.image,cv=gk,method='predict_proba')[:,1]);print('AUC all',round(full,3),'miss both n',y.sum())
grp=dict(type=list(pd.get_dummies(B.cls).columns),size=['size','ar'],faint=['faint','ring'],crowd=['gap','n'],place=['edge','center'],copper=['copper'])
for n,c in grp.items():
    a=roc_auc_score(y,cross_val_predict(GB(random_state=0),X.drop(columns=c),y,groups=B.image,cv=gk,method='predict_proba')[:,1]);o=roc_auc_score(y,cross_val_predict(GB(random_state=0),X[c],y,groups=B.image,cv=gk,method='predict_proba')[:,1]);print(n,'alone',round(o,3),'without',round(a,3))
B.to_pickle('r2/B2.pkl')

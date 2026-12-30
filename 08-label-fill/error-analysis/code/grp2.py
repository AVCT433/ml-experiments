import pandas as pd,numpy as np
N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"];bx=['x1','y1','x2','y2']
B=pd.read_pickle('r2/B2.pkl');B['c']=B.cls.map(N.index);L7='/mnt/project-files/study/07-dspcbsd/logs/'
S=pd.read_csv(L7+'summary.csv').set_index(['model','seed']).threshold
F={('claude',42):('r2/preds_claude_s42.csv.gz',.49),('claude',43):('r2/preds_claude_s43.csv.gz',.44),('base',42):(L7+'preds_rfdetr_s42.csv.gz',.46),('base',43):(L7+'preds_rfdetr_s43.csv.gz',.43),('yolo',42):(L7+'preds_yolov8s_s42.csv.gz',S['yolov8s',42]),('yolo',43):(L7+'preds_yolov8s_s43.csv.gz',S['yolov8s',43])}
def ov(p,Q):
    I=np.clip(np.minimum(p[2],Q[:,2])-np.maximum(p[0],Q[:,0]),0,None)*np.clip(np.minimum(p[3],Q[:,3])-np.maximum(p[1],Q[:,1]),0,None)
    a=(p[2]-p[0])*(p[3]-p[1]);b=np.maximum((Q[:,2]-Q[:,0])*(Q[:,3]-Q[:,1]),1e-6);return I/(a+b-I),I/a,I/b
rng=np.random.default_rng(0);OUT={}
for (a,s),(f,t) in F.items():
    P=pd.read_csv(f);P=P[(P.part=='val')];PG={i:(q.cls.values,q.conf.values,q[bx].values.astype(float)) for i,q in P.groupby('image')};rows=[]
    for im,g in B.groupby('image'):
        c,cf,pb=PG.get(im,(np.array([]),np.array([]),np.zeros((0,4))));gb=g[bx].values.astype(float);gc=g.c.values
        # match
        used=np.zeros(len(gb),bool);hit=np.zeros(len(gb),bool)
        for q in np.argsort(-cf,kind='stable'):
            if cf[q]<t: break
            iu=np.where((gc==c[q])&~used,ov(pb[q],gb)[0],-1)
            if iu.max()>=.5: used[iu.argmax()]=True;hit[iu.argmax()]=True
        for k in range(len(gb)):
            same=gc==gc[k];on=(c==gc[k])&(cf>=t);iu,sp,sg=ov(gb[k],pb) if len(pb) else (np.zeros(0),)*3
            ncov=max([(ov(pb[q],gb[same])[2]>=.6).sum() for q in np.where(on&(sp>=.6))[0]] or [0]);sm=on&(sg>=.6)&(iu<.5)
            tch=on&(iu>=.1);own=cf[(c==gc[k])&(iu>=.5)];big=cf[on&(sp>=.6)]
            # control: same size box, random place in same photo
            w,h=gb[k,2]-gb[k,0],gb[k,3]-gb[k,1];x,y=rng.uniform(0,max(226-w,1e-3)),rng.uniform(0,max(226-h,1e-3));ci=ov(np.array([x,y,x+w,y+h]),pb)[0] if len(pb) else np.zeros(0);co=cf[(c==gc[k])&(ci>=.5)]
            rows.append((g.index[k],hit[k],tch.any(),ncov,sm.sum(),own.max() if len(own) else 0,big.max() if len(big) else 0,co.max() if len(co) else 0))
    D=pd.DataFrame(rows,columns=['ix','hit','tch','ncov','nsm','own','big','ctl']).set_index('ix').join(B[['image','cls','size','gap']]);OUT[a,s]=D
    M=D[~D.hit&D.tch];k=np.select([M.ncov>=2,M.nsm>=2,M.nsm==1],['A big over many','B many in one','B one piece'],'C size/pos');vc=pd.Series(k).value_counts()
    y=M[M.ncov>=2];u=D[~D.hit&(D.ncov>=2)]
    print(a,s,'thr',t,'recall',D.hit.mean().round(3),'miss',(~D.hit).sum(),'loc-miss',len(M),(vc/len(M)).round(2).to_dict(),vc.to_dict());print('   A: own>=.001/.01/.05/.1',[(y.own>=q).mean().round(2) for q in(.001,.01,.05,.1)],'med own %.2f big %.2f'%(y.own.median(),y.big.median()),'control',[(y.ctl>=q).mean().round(2) for q in(.001,.01,.05,.1)])
import pickle;pickle.dump(OUT,open('r2/grp2.pkl','wb'))
c=OUT['claude',42].join(OUT['claude',43][['hit','ncov','nsm','tch']],rsuffix='b')
for n,m in(('A',(c.ncov>=2)&(c.ncovb>=2)),('B',(c.nsm>=1)&(c.nsmb>=1)&(c.ncov<2)&(c.ncovb<2))): x=c[~c.hit&~c.hitb&m];print(n,'both seeds',len(x),x.cls.value_counts().to_dict(),'photos local',sum(__import__('os').path.exists(f'r2/ph/{i}.jpg') for i in x.image))

import pandas as pd,numpy as np,pickle
B=pd.read_pickle('r2/B2.pkl');O=pickle.load(open('r2/grp2.pkl','rb'));L=pd.read_pickle('r2/lab.pkl')
print('scratch labels',L[L.cls=='scratch'].groupby('part').agg(n=('image','size'),im=('image','nunique')))
for s in(42,43):
    D=O['claude',s];M=D[~D.hit&D.tch];A=M.ncov>=2;Bm=~A&(M.nsm>=1);C=~A&~Bm
    print(s,'recall',D.hit.mean().round(4),'all loc fixed +',round(len(M)/4092*100,1),'A+B2 +',round((A.sum()+(M.nsm>=2).sum())/4092*100,1),'scratch loc',(M.cls=='scratch').sum(),'scratch recall',D[D.cls=='scratch'].hit.mean().round(3),'size med A/B/C',M[A]['size'].median(),M[Bm]['size'].median(),M[C]['size'].median(),'B1 non-scratch med',M[Bm&(M.cls!='scratch')]['size'].median())
P=pd.read_csv('r2/preds_claude_s43.csv.gz');a=pd.read_csv('r2/gA.csv');b=pd.read_csv('r2/gB.csv');print(a.iloc[[12,16,17]][['ix','image','cls']],b.iloc[[0,20]][['ix','image','cls']])
bx=['x1','y1','x2','y2']
for im,c in((a.image[16],4),(a.image[12],6),(b.image[0],6),(b.image[20],4)):
    print(im);print(B[(B.image==im)][['cls']+bx].round(0).to_string());print(P[(P.image==im)&(P.cls==c)].head(12)[['conf']+bx].round(2).to_string())

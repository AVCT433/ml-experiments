import pickle,numpy as np,pandas as pd,sys
from PIL import Image,ImageDraw,ImageFont
B=pd.read_pickle('B2.pkl');new=pd.read_pickle('new.pkl');K=pd.read_csv('picks.csv',dtype={'image':str});g,R,j=pickle.load(open('R.pkl','rb'));N=["short","spur","spurious_copper","open","mousebite","hole_breakout","scratch","conductor_foreign","base_foreign"]
rng=np.random.default_rng(3);T={42:.49,43:.44};F=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',14)
GB={i:q for i,q in B.groupby('image')};im=lambda n:Image.open(f'ph/{n}.jpg').convert('RGB')
def crop(I,b,z=300,m=26,mn=56):
    W,H=I.size;cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2;s=min(max(b[2]-b[0]+2*m,b[3]-b[1]+2*m,mn),max(W,H));x0=min(max(cx-s/2,0),max(W-s,0));y0=min(max(cy-s/2,0),max(H-s,0));return I.crop((round(x0),round(y0),round(x0+s),round(y0+s))).resize((z,z),Image.LANCZOS),x0,y0,z/s
def corners(d,b,x0,y0,k,col,w=2):
    a=[(b[0]-x0)*k-3,(b[1]-y0)*k-3,(b[2]-x0)*k+3,(b[3]-y0)*k+3];l=max(7,min(a[2]-a[0],a[3]-a[1])*.22)
    for x,sx in((a[0],1),(a[2],-1)):
        for y,sy in((a[1],1),(a[3],-1)): d.line([x,y,x+sx*l,y],fill=col,width=w);d.line([x,y,x,y+sy*l],fill=col,width=w)
def box(d,b,x0,y0,k,col,w=2): d.rectangle([(b[0]-x0)*k,(b[1]-y0)*k,(b[2]-x0)*k,(b[3]-y0)*k],outline=col,width=w)
def tile(no,name,img,b,preds=None,ex=None,gt=True,tgt='#00e060'):
    I=im(img);z=300;C=Image.new('RGB',(z*3+12,z+22),'white');d=ImageDraw.Draw(C);d.text((3,0),f'{no}  {name}',fill='black',font=F)
    p,x0,y0,k=crop(I,b);raw=p.copy();q=ImageDraw.Draw(p);corners(q,b,x0,y0,k,tgt);C.paste(p,(0,20))
    if preds is not None:
        q=ImageDraw.Draw(raw)
        for r in GB[img].itertuples(): box(q,[r.x1,r.y1,r.x2,r.y2],x0,y0,k,'#b0b0b0',1)
        box(q,b,x0,y0,k,tgt)
        for c,cf,bb,up in preds: box(q,bb,x0,y0,k,'#ff3030' if up else '#ffa500');q.text(((bb[0]-x0)*k+2,(bb[1]-y0)*k-15),f'{N[c][:9]} {cf:.2f}',fill='#ff3030' if up else '#ffa500',font=F)
        C.paste(raw,(z+6,20))
    W=max(I.size);f=I.resize((round(I.size[0]*z/W),round(I.size[1]*z/W)),Image.LANCZOS);q=ImageDraw.Draw(f)
    if gt:
        for r in GB[img].itertuples(): box(q,[r.x1,r.y1,r.x2,r.y2],0,0,z/W,'#00e060',1)
    corners(q,b,0,0,z/W,'#ff3030' if preds is None else tgt)
    C.paste(f,((z+6)*(2 if preds is not None else 1),20))
    if preds is None and ex is not None: e,*_=crop(im(ex[0]),ex[1]);q=ImageDraw.Draw(e);corners(q,ex[1],_[0],_[1],_[2],'#00e060');C.paste(e,((z+6)*2,20))
    return C
def write(T,pre,cols=2,rows=5):
    n=cols*rows
    for s in range(0,len(T),n):
        w,h=T[0].size;S=Image.new('RGB',(cols*w+10,rows*(h+6)),'#888')
        for i,t in enumerate(T[s:s+n]): S.paste(t,((i%cols)*(w+10),(i//cols)*(h+6)))
        S.save(f'{pre}_{s//n+1:02d}.jpg',quality=88)
    print(pre,len(T),(len(T)-1)//n+1)
bb=lambda r:[r.x1,r.y1,r.x2,r.y2]
def same(img,c,b):
    q=GB.get(img);q=q[(q.cls==c)] if q is not None else []
    for r in (q.itertuples() if len(q) else []):
        if [round(v) for v in bb(r)]!=[round(v) for v in b]: return (img,bb(r))
import os;os.makedirs('sh',exist_ok=True)
A=[];ka=[]
for grp in('miss_low_conf','miss_box_off','miss_wrong_type','miss_nothing'):
    for ix in K[K.grp==grp].idx:
        r=B.loc[ix];P=R['claude',43][1];P=P[(P.image==r.image)&(P.conf>=.08)];b=bb(r);pr=[]
        for p in P.sort_values('conf').itertuples():
            iw=max(0,min(b[2],p.x2)-max(b[0],p.x1))*max(0,min(b[3],p.y2)-max(b[1],p.y1));u=(b[2]-b[0])*(b[3]-b[1])+(p.x2-p.x1)*(p.y2-p.y1)-iw
            if iw/u>.1 : pr.append((p.cls,p.conf,bb(p),p.conf>=.44))
        ka.append((len(ka)+1,grp,ix));A.append(tile(len(ka),f'{grp} | label={r.cls}',r.image,b,pr[-4:]))
pd.DataFrame(ka,columns=['no','grp','idx']).to_csv('keyA.csv',index=False);write(A,'sh/A')
q=K[K.grp.isin(['none6','all6'])];q=q.iloc[rng.permutation(len(q))].reset_index(drop=True);q['no']=q.index+1;q.to_csv('keyB.csv',index=False)
write([tile(r.no,f'label={B.cls[r.idx]}',r.image,bb(B.loc[r.idx]),ex=same(r.image,B.cls[r.idx],bb(B.loc[r.idx])),gt=True,tgt='#ff3030') for r in q.itertuples()],'sh/B')
rows=[dict(kind='new',image=r.image,cls=r.cls,b=bb(r),idx=r.Index) for r in new.itertuples()]
imgs=sorted(K.image.unique());pool=B[B.image.isin(imgs)&~B.main&(B.cls!='hole_breakout')];pool=pool.iloc[rng.permutation(len(pool))[:30]]
rows+=[dict(kind='real',image=r.image,cls=r.cls,b=bb(r),idx=r.Index) for r in pool.itertuples()]
al=pd.concat([R[k][1] for k in R]);al=al[al.conf>=.08];n=0
while n<30:
    i=imgs[rng.integers(len(imgs))];I=im(i);W,H=I.size;s=rng.choice(new.x2-new.x1),rng.choice(new.y2-new.y1);s=[float(np.clip(v,8,60)) for v in s];x,y=rng.uniform(2,W-s[0]-2),rng.uniform(2,H-s[1]-2);b=[x,y,x+s[0],y+s[1]]
    O=np.r_[B[B.image==i][['x1','y1','x2','y2']].values,al[al.image==i][['x1','y1','x2','y2']].values,j[j.image==i][['x1','y1','x2','y2']].values.astype(float)]
    if len(O) and (np.clip(np.minimum(b[2]+6,O[:,2])-np.maximum(b[0]-6,O[:,0]),0,None)*np.clip(np.minimum(b[3]+6,O[:,3])-np.maximum(b[1]-6,O[:,1]),0,None)).max()>0: continue
    a=np.asarray(I.convert('L'),float)[int(y):int(y+s[1]),int(x):int(x+s[0])]
    if a.std()<8 and rng.random()<.8: continue
    rows.append(dict(kind='normal',image=i,cls=rng.choice(new.cls),b=b,idx=-1));n+=1
q=[rows[i] for i in rng.permutation(len(rows))]
pd.DataFrame([dict(no=i+1,**{k:v for k,v in r.items() if k!='b'}) for i,r in enumerate(q)]).to_csv('keyC.csv',index=False)
def tc(no,r):
    hide=GB
    if r['kind']=='real': GB[r['image']]=GB[r['image']].drop(index=r['idx'])
    t=tile(no,r['cls'],r['image'],r['b'],ex=same(r['image'],r['cls'],r['b']),tgt='#ff3030')
    if r['kind']=='real': GB[r['image']]=B[B.image==r['image']]
    return t
write([tc(i+1,r) for i,r in enumerate(q)],'sh/C')

exec(open('sheets.py').read().split("import os;os.makedirs")[0])
import os
rng=np.random.default_rng(21);loc=B.image.map(lambda i:os.path.exists(f'ph/{i}.jpg'))
fb=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',15)
def tl(no,name,img,bs,cols,z=360,m=12,mn=44):
    u=[min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
    p,x0,y0,k=crop(im(img),u,z=z,m=m,mn=mn);d=ImageDraw.Draw(p)
    for b,c,t in zip(bs,cols,'AB'):
        corners(d,b,x0,y0,k,c,2)
        if len(bs)>1: d.text(((b[0]-x0)*k,max((b[1]-y0)*k-20,0)),t,fill=c,font=fb)
    d.rectangle([5,z-9,5+10*k,z-5],fill='white',outline='black');C=Image.new('RGB',(z,z+22),'white');C.paste(p,(0,22));ImageDraw.Draw(C).text((3,0),f'{no}  {name}  bar=10px',fill='black',font=F);return C
cap={'spur':120};rows=[]
for c in('mousebite','open','conductor_foreign','spur','base_foreign','spurious_copper','short'):
    q=B[loc&(B.cls==c)&(B['size']>=10)];q=q.iloc[rng.permutation(len(q))[:cap.get(c,999)]];rows+=[(ix,c) for ix in q.index]
rng.shuffle(rows);I=pd.DataFrame(rows,columns=['idx','cls']);I['idx']=I.idx.astype(int);I['no']=range(1,len(I)+1);I.to_csv('cons/keyI.csv',index=False)
write([tl(r.no,r.cls,B.image[r.idx],[bb(B.loc[r.idx])],['#00e060']) for r in I.itertuples()],'cons/I',cols=5,rows=4)
r=[]
for (i,c),g in B[loc&(B.cls!='hole_breakout')].groupby(['image','cls']):
    for a in range(len(g)):
        for b in range(a):
            p,q=bb(g.iloc[a]),bb(g.iloc[b]);d=np.hypot(max(p[0]-q[2],q[0]-p[2],0),max(p[1]-q[3],q[1]-p[3],0))
            if d<=30: r.append((i,c,int(g.index[a]),int(g.index[b]),d))
P=pd.DataFrame(r,columns=['image','cls','a','b','d']);print(P.cls.value_counts().to_dict())
P=pd.concat([g.iloc[rng.permutation(len(g))[:70]] for _,g in P.groupby('cls')]);P=P.iloc[rng.permutation(len(P))].reset_index(drop=True);P['no']=P.index+1;P.to_csv('cons/keyP.csv',index=False)
write([tl(r.no,r.cls,r.image,[bb(B.loc[r.a]),bb(B.loc[r.b])],['#00e060','#ffe000']) for r in P.itertuples()],'cons/P',cols=5,rows=4)
print(I.cls.value_counts().to_dict(),len(P))

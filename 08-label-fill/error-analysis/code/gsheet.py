import pickle,os,numpy as np,pandas as pd
os.chdir('/home/user/w/r2');src=open('sheets.py').read().split("import os;os.makedirs")[0];exec(src)
O=pickle.load(open('grp2.pkl','rb'));c=O['claude',42].join(O['claude',43][['hit','ncov','nsm','tch']],rsuffix='b');loc=c.image.map(lambda i:os.path.exists(f'ph/{i}.jpg'))
A=c[~c.hit&~c.hitb&(c.ncov>=2)&(c.ncovb>=2)&loc];Bb=c[~c.hit&~c.hitb&(c.nsm>=1)&(c.nsmb>=1)&(c.ncov<2)&(c.ncovb<2)&loc]
P=pd.read_csv('preds_claude_s43.csv.gz');P=P[(P.part=='val')&(P.conf>=.44)]
def t2(no,ix,extra=''):
    r=B.loc[ix];b=bb(r);z=380;ci=N.index(r.cls);C=Image.new('RGB',(z*2+8,z+24),'white');d=ImageDraw.Draw(C);d.text((3,0),f'{no} {r.cls} {extra}',fill='black',font=F)
    q=P[(P.image==r.image)&(P.cls==ci)];u=[b[0],b[1],b[2],b[3]]
    for p in q.itertuples():
        if min(b[2],p.x2)>max(b[0],p.x1) and min(b[3],p.y2)>max(b[1],p.y1): u=[min(u[0],p.x1),min(u[1],p.y1),max(u[2],p.x2),max(u[3],p.y2)]
    p0,x0,y0,k=crop(im(r.image),u,z=z,m=14,mn=60);raw=p0.copy();dd=ImageDraw.Draw(p0)
    for g_ in GB[r.image].itertuples(): 
        if g_.cls==r.cls: box(dd,bb(g_),x0,y0,k,'#00e060',2)
    for p in q.itertuples(): e=3;dd.rectangle([(p.x1-x0)*k-e,(p.y1-y0)*k-e,(p.x2-x0)*k+e,(p.y2-y0)*k+e],outline='#ff3030',width=2)
    corners(dd,b,x0,y0,k,'#ffe000',3);C.paste(raw,(0,22));C.paste(p0,(z+8,22));d.text((z+8,2),f'{z/k:.0f}px wide',fill='black',font=F);return C
if __name__=='__main__':
    # one per photo+class group in A
    a=A.reset_index().drop_duplicates(['image','cls']);b_=Bb.reset_index().drop_duplicates(['image','cls']);print(len(A),len(a),len(Bb),len(b_))
    write([t2(f'A{i+1}',r.ix) for i,r in enumerate(a.itertuples())],'sh/GA',cols=2,rows=4);write([t2(f'B{i+1}',r.ix) for i,r in enumerate(b_.itertuples())],'sh/GB',cols=2,rows=4)
    a.to_csv('gA.csv');b_.to_csv('gB.csv')

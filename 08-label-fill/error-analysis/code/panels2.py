exec(open('panels.py').read().split("panel('2_grouping'")[0])
OR='#ff9800'
def shot(img,c,box_,gt,pr,cand=(),m=14,mn=50):
    p,x0,y0,k=crop(im(img),box_,z=Z,m=m,mn=mn);d=ImageDraw.Draw(p);f2=f(22,True)
    for b in gt: box(d,b,x0,y0,k,G,4)
    for col,L_ in((RD,pr),(OR,cand)):
        for b,t in L_:
            e=5;q=[(b[0]-x0)*k-e,(b[1]-y0)*k-e,(b[2]-x0)*k+e,(b[3]-y0)*k+e];d.rectangle(q,outline=col,width=4)
            if t: w=d.textlength(t,font=f2);x=min(max(q[0]-w-8,4),Z-w-6);y=(q[1]+q[3])/2-16;d.rectangle([x-3,y,x+w+3,y+30],fill='#000000');d.text((x,y-2),t,fill=col,font=f2)
    return p
def panel2(fn,title,sub,items):
    global pic
    pic=lambda im_:im_
    panel(fn,title,sub,[dict(i,pic=(i['img'],)) for i in items])
P=pd.read_csv('preds_claude_s43.csv.gz');gt=lambda i,c:[bb(r) for r in B[(B.image==i)&(B.cls==c)].itertuples()]
pr=lambda i,c,t=.44:[(bb(r),None) for r in P[(P.image==i)&(P.cls==N.index(c))&(P.conf>=t)].itertuples()]
g=gt('0080444','scratch')[0];h=gt('S_11925143','scratch')[:2];hu=[min(b[0] for b in h),min(b[1] for b in h),max(b[2] for b in h),max(b[3] for b in h)]
mb='Y_001359';gm=gt(mb,'mousebite');u=[102,90,124,204]
c=B[(B.cls=='scratch')&B.all6]
panel2('7_rule_scratch','비슷한 긁힌 자국인데 라벨이 묶는 방식이 다르다','앞의 두 사진은 모두 긁힌 자국(scratch)이 두 줄입니다. 묶는 규칙이 일정하지 않아 보입니다.',[
 dict(head='라벨이 1개로 묶음',img=shot('0080444','scratch',g,[g],pr('0080444','scratch'),m=10),tags=[(G,'라벨: 1개'),(RD,'모델: 2개')],cap='두 줄이 멀리 떨어져 있는데 한 상자로 묶었습니다.'),
 dict(head='라벨이 2개로 나눔',img=shot('S_11925143','scratch',hu,h,pr('S_11925143','scratch')[:1],m=10),tags=[(G,'라벨: 2개'),(RD,'모델: 1개')],cap='두 줄이 더 가까운데 따로따로 나눴습니다. 모델은 이번엔 하나로 묶었습니다.'),
 dict(head='줄이 하나면',img=shot(c.image[2181],'scratch',bb(B.loc[2181]),[bb(B.loc[2181])],[x for x in pr(c.image[2181],'scratch') if abs(x[0][0]-B.loc[2181].x1)<8],m=16),tags=[(G,'라벨: 1개'),(RD,'모델: 1개')],cap='헷갈릴 것이 없어 잘 맞힙니다.')])
q=P[(P.image==mb)&(P.cls==4)];cand=[]
for b in gm:
    v=[(r.conf,bb(r)) for r in q.itertuples() if (lambda I,a:I/a>=.5)(*(lambda p:(max(0,min(b[2],p[2])-max(b[0],p[0]))*max(0,min(b[3],p[3])-max(b[1],p[1])),(b[2]-b[0])*(b[3]-b[1])+(p[2]-p[0])*(p[3]-p[1])-max(0,min(b[2],p[2])-max(b[0],p[0]))*max(0,min(b[3],p[3])-max(b[1],p[1]))))(bb(r)))];w=max(v);print(b,w);cand.append((w[1],f'{w[0]:.2f}'))
big=pr(mb,'mousebite');print(big,q.conf.max())
panel2('8_candidates','모델이 상자를 합친 것이 아니라, 큰 상자를 골랐다','파인 불량(mousebite)이 이어진 곳입니다. 숫자는 모델의 확신도(confidence)입니다.',[
 dict(head='① 라벨',img=shot(mb,'m',u,gm,[],m=8),tags=[(G,'라벨: 3개')],cap='파인 곳마다 따로 표시했습니다.'),
 dict(head='② 모델이 낸 후보',img=shot(mb,'m',u,[],[(big[0][0],'0.83')],cand,m=8),tags=[(OR,'조각 상자 3개'),(RD,'큰 상자 1개')],cap='조각 상자도 냈지만 확신도가 아주 낮습니다.'),
 dict(head='③ 최종 답',img=shot(mb,'m',u,[],big,m=8),tags=[(RD,'모델: 1개')],cap='기준선 0.44를 넘은 큰 상자만 남았습니다. 조각 셋은 놓친 것이 됩니다.')])

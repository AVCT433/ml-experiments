src=open('sheets.py').read().split("import os;os.makedirs")[0];exec(src)
A_=pd.read_csv('keyA.csv').set_index('no').idx;Bk=pd.read_csv('keyB.csv').set_index('no').idx
f=lambda s,b=False:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc'%('Bold' if b else 'Regular'),s,index=1)
G,RD,INK,SUB='#00c853','#ff2d2d','#1a1a1a','#5a5a5a';Z=384;GAP=18;W=3*Z+4*GAP
def wrap(d,t,ft,w):
    out=[]
    for para in t.split('\n'):
        cur=''
        for wd in para.split(' '):
            n=(cur+' '+wd).strip()
            if d.textlength(n,font=ft)<=w: cur=n
            else: out.append(cur);cur=wd
        out.append(cur)
    return out
def pic(kind,no,m,model):
    r=B.loc[int((Bk if kind=='ok' else A_)[no])];b=bb(r);p,x0,y0,k=crop(im(r.image),b,z=Z,m=m,mn=70);d=ImageDraw.Draw(p)
    P=R['claude',43][1];P=P[(P.image==r.image)&(P.conf>=.44)]
    if kind!='ok':
        for q in GB[r.image].itertuples():
            if model=='all' and bb(q)!=b: box(d,bb(q),x0,y0,k,G,3)
    for q in P.itertuples():
        iw=max(0,min(b[2],q.x2)-max(b[0],q.x1))*max(0,min(b[3],q.y2)-max(b[1],q.y1))
        if kind!='ok' and iw>0 and model in('all','one'): e=4;d.rectangle([(q.x1-x0)*k-e,(q.y1-y0)*k-e,(q.x2-x0)*k+e,(q.y2-y0)*k+e],outline=RD,width=4);print(no,N[q.cls],round(q.conf,2))
    if model=='all': box(d,b,x0,y0,k,G,3)
    else: corners(d,b,x0,y0,k,G,4)
    print(no,r.image,r.cls,'all6' if r.all6 else r.why_claude42,r.why_claude43);return p
def panel(fn,title,sub,items):
    d=ImageDraw.Draw(Image.new('RGB',(1,1)));T=wrap(d,sub,f(27),W-2*GAP);caps=[wrap(d,i['cap'],f(26),Z) for i in items]
    H=74+len(T)*38+18+44+Z+14+max(sum(1 for _ in i['tags'])*36+len(c)*37 for i,c in zip(items,caps))+22
    S=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(S);d.text((GAP,14),title,fill=INK,font=f(38,True));y=74
    for t in T: d.text((GAP,y),t,fill=SUB,font=f(27));y+=38
    y+=18
    for i,(it,c) in enumerate(zip(items,caps)):
        x=GAP+i*(Z+GAP);d.text((x,y),it['head'],fill=INK,font=f(28,True));S.paste(pic(*it['pic']),(x,y+44));yy=y+44+Z+14
        for col,t in it['tags']: d.rectangle([x+1,yy+9,x+19,yy+27],outline=col,width=5);d.text((x+30,yy),t,fill=INK,font=f(25,True));yy+=36
        for t in c: d.text((x,yy),t,fill=INK,font=f(26));yy+=37
    S.save(f'out/{fn}.png')
panel('2_grouping','1. 어디까지가 한 개인지 갈린다 (약 34%)','같은 불량을 찾았는데, 라벨과 모델이 묶은 범위가 달라 틀린 것으로 셉니다.',[
 dict(head='맞힌 예',pic=('ok',121,30,None),tags=[(G,'라벨: mousebite')],cap='구리 가장자리가 파인 불량. 하나만 뚜렷이 있어 범위가 분명합니다.'),
 dict(head='틀린 예',pic=('x',49,34,'all'),tags=[(G,'라벨: mousebite 3개'),(RD,'모델: 하나로 묶음')],cap='파인 곳이 줄줄이 이어집니다. 라벨은 셋으로 나눴고 모델은 하나로 봤습니다.'),
 dict(head='틀린 예',pic=('x',43,60,'all'),tags=[(G,'라벨: scratch 따로따로'),(RD,'모델: 넓게 하나')],cap='긁힌 자국이 여러 줄입니다. 몇 줄을 한 개로 셀지 정답이 뚜렷하지 않습니다.')])
panel('3_small_faint','2. 너무 작거나 흐리다 (약 30%)','모델이 그 자리를 보기는 했지만, 확신이 낮아 불량이라고 답하지 못한 경우가 많습니다.',[
 dict(head='맞힌 예',pic=('ok',126,30,None),tags=[(G,'라벨: spur')],cap='선 옆으로 구리가 삐져나온 불량. 크고 뚜렷합니다.'),
 dict(head='틀린 예',pic=('x',7,26,None),tags=[(G,'라벨: spur')],cap='같은 불량인데 거의 티가 안 납니다. 모델 확신 0.33으로 기준 0.44에 못 미쳤습니다.'),
 dict(head='틀린 예',pic=('x',9,24,None),tags=[(G,'라벨: conductor_foreign')],cap='구리 위에 묻은 이물. 바탕 얼룩과 비슷해서 확신이 0.17뿐이었습니다.')])
panel('4_name','3. 이름이 헷갈린다 (약 26%)','위치는 맞혔는데 불량 종류를 다르게 답했습니다. 라벨끼리도 기준이 엇갈립니다.',[
 dict(head='맞힌 예',pic=('ok',120,30,None),tags=[(G,'라벨: spurious_copper')],cap='빈 자리에 구리 조각이 따로 떨어져 있는 불량. 주변에 아무것도 없어 분명합니다.'),
 dict(head='틀린 예',pic=('x',77,30,'one'),tags=[(G,'라벨: spur'),(RD,'모델: spurious_copper')],cap='떨어져 있는 듯한 가는 구리. 라벨은 "삐져나온 구리"입니다.'),
 dict(head='틀린 예',pic=('x',83,30,'one'),tags=[(G,'라벨: spurious_copper'),(RD,'모델: spur')],cap='왼쪽 사진과 비슷한 모양인데 라벨은 "떨어진 구리"입니다. 모델은 이번엔 반대로 답했습니다.')])
panel('5_label_odd','4. 라벨이 이상해 보인다 (약 6%)','모델 답이 더 그럴듯하거나, 불량이 아닐 수도 있는 자리입니다.',[
 dict(head='맞힌 예',pic=('ok',74,30,None),tags=[(G,'라벨: mousebite')],cap='구리 가장자리가 안으로 파인 불량입니다.'),
 dict(head='틀린 예',pic=('x',87,28,'one'),tags=[(G,'라벨: spur'),(RD,'모델: mousebite')],cap='안으로 파였는데 라벨은 "삐져나온 구리"입니다. 모델 답이 맞아 보입니다.'),
 dict(head='틀린 예',pic=('x',14,40,None),tags=[(G,'라벨: mousebite')],cap='구멍 옆을 지나며 선이 양쪽 다 매끈하게 좁아집니다. 일부러 그렇게 설계한 모양 같습니다.')])

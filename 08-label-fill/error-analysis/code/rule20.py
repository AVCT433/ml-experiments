exec(open('ph43.py').read().split("T=[]")[0])
f=lambda s,b=False:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc'%('Bold' if b else 'Regular'),s,index=1)
G,OR='#00d84a','#ff9800';Z=590;K=Z/226;GAP=16;W=2*Z+3*GAP
C=[(2,[(46,18,104,45),(96,109,159,136)],'1개 → 2개','두 줄이 70픽셀쯤 떨어짐'),
(34,[(26,174,82,198),(163,191,183,208)],'1개 → 2개','77픽셀쯤 떨어짐. 오른쪽 것은 작음'),
(3,[(73,62,104,77),(82,141,112,164),(54,194,74,206),(197,28,225,47),(153,88,190,197)],'3개 → 6개','한 구리 위에 드문드문 있음'),
(20,[(90,117,147,154),(170,48,191,58),(92,158,213,226)],'1개 → 3개','크게 하나로 묶여 있음'),
(28,[(77,27,115,46),(6,68,56,125),(0,162,102,226)],'1개 → 3개','검은 부분까지 걸친 큰 상자'),
(23,[(0,56,66,112),(145,56,226,136)],'3개 → 4개','가운데 상자의 왼쪽과 오른쪽이 멂'),
(30,[(145,100,179,137)],'3개 → 2개','10픽셀쯤 떨어진 두 줄을 묶음'),
(27,None,'그대로 2개','위 상자의 두 자국이 29픽셀. 아슬아슬함'),
(40,None,'그대로 2개','같은 줄 같지만 50픽셀쯤 끊김'),
(24,None,'그대로 2개','한 줄이 검은 부분에서 끊김'),
(16,None,'그대로 3개','아래 두 묶음이 45픽셀쯤 떨어짐'),
(22,None,'그대로 2개','75픽셀쯤 떨어짐'),
(17,None,'그대로 2개','왼쪽 두 줄은 가깝고, 위의 줄은 멂'),
(13,None,'그대로 1개','28픽셀 안쪽으로 띄엄띄엄 이어짐'),
(9,None,'그대로 1개','두 줄이 16픽셀쯤'),
(12,None,'그대로 2개','왼쪽은 여러 줄이 촘촘함'),
(14,None,'그대로 1개','나란한 줄이 여러 개'),
(38,None,'그대로 3개','방향이 다른 자국이 엇갈림'),
(1,None,'그대로 5개','같은 자국이지만 구리 조각이 다섯'),
(36,None,'그대로 4개','고리마다 구리 조각이 다름')]
def tl(no,n,pr,t,c):
    i=L[n-1];p=im(i).resize((Z,round(im(i).size[1]*K)),Image.LANCZOS);d=ImageDraw.Draw(p)
    for r in GB[i].itertuples():
        if r.cls=='scratch': d.rectangle([v*K for v in bb(r)],outline=G,width=4)
    for b in pr or []: d.rectangle([v*K for v in b],outline=OR,width=5)
    d.rectangle([14,Z-20,14+30*K,Z-13],fill='white',outline='black');d.rectangle([0,0,62,50],fill='black');d.text((31,24),str(no),fill='white',font=f(32,True),anchor='mm')
    S=Image.new('RGB',(Z,Z+92),'white');S.paste(p,(0,0));d=ImageDraw.Draw(S);d.text((2,Z+4),t,fill='#1a1a1a',font=f(30,True));d.text((2,Z+46),c,fill='#444',font=f(26));return S
def sheet(fn,title,sub,ns):
    rows=(len(ns)+1)//2;y0=66+40*len(sub)+16;S=Image.new('RGB',(W,y0+rows*(Z+92+14)),'white');d=ImageDraw.Draw(S);d.text((GAP,10),title,fill='#1a1a1a',font=f(38,True))
    for j,(col,s) in enumerate(sub):
        x=GAP
        if col: d.rectangle([x,66+40*j+9,x+24,66+40*j+31],outline=col,width=6);x+=36
        d.text((x,66+40*j),s,fill='#333',font=f(28))
    for j,no in enumerate(ns): S.paste(tl(no,*C[no-1]),(GAP+(j%2)*(Z+GAP),y0+(j//2)*(Z+92+14)))
    S.save(f'out/{fn}.png')
bar=(None,'왼쪽 아래 흰 막대가 30픽셀입니다.')
sheet('9_rule_change','규칙대로면 바뀌는 것 (1~7)',[(G,'원래 라벨'),(OR,'규칙 초안대로 바꾼 것'),bar],range(1,8))
sheet('10_rule_keep_a','그대로 두는 것 (8~14)',[(G,'원래 라벨. 8, 9, 10번이 가장 헷갈리는 경우입니다.'),bar],range(8,15))
sheet('11_rule_keep_b','그대로 두는 것 (15~20)',[(G,'원래 라벨'),bar],range(15,21))
pd.DataFrame([(k+1,L[n-1],t,c) for k,(n,_,t,c) in enumerate(C)],columns=['no','image','labels','note']).to_csv('rule20.csv',index=False)

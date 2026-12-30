# README 7-7 그림: 종류마다 라벨이 어떻게 묶였나. 예와 거리는 AI가 사진을 보고 고르고 잰 것
import sys
exec(open('sheets.py').read().split("import os;os.makedirs")[0])
ff=lambda s,b=False:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc'%('Bold' if b else 'Regular'),s)
Pk=pd.read_csv('cons/P_all.csv').set_index('no')
two=lambda n:(Pk.image[n],[bb(B.loc[Pk.a[n]]),bb(B.loc[Pk.b[n]])]);one=lambda i:(B.image[i],[bb(B.loc[i])])
def fig(fn,title,sub,rows,z=520):
    pad=36;W=2*z+3*pad;hr=66;hc=60;H=150+len(rows)*(hr+z+hc+22)+56;C=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(C)
    d.text((pad,24),title,font=ff(36,True),fill='#111');d.text((pad,80),sub,font=ff(24),fill='#444');y=140
    for h,v,col,ps in rows:
        d.text((pad,y+14),h,font=ff(29,True),fill='#111');w=d.textlength(v,font=ff(25,True));d.rounded_rectangle([W-pad-w-28,y+12,W-pad,y+54],10,fill=col);d.text((W-pad-w-14,y+14),v,font=ff(25,True),fill='white')
        for i,((img,bs),c) in enumerate(ps):
            u=[min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)];p,x0,y0,k=crop(im(img),u,z=z,m=12,mn=44);q=ImageDraw.Draw(p)
            for b,e in zip(bs,('#00e060','#ffd800')): box(q,b,x0,y0,k,e,4)
            q.rectangle([10,z-18,10+10*k,z-10],fill='white',outline='black');x=pad+i*(z+pad);C.paste(p,(x,y+hr));d.text((x,y+hr+z+8),c,font=ff(26),fill='#222')
        y+=hr+z+hc+22
    d.text((pad,H-46),'사진: DsPCBSD+ (Lv 외, 2024, CC BY 4.0). 거리는 AI가 눈으로 잰 것. 흰 막대 = 10픽셀',font=ff(21),fill='#666');C.save(fn);print(fn,C.size)
GN,AM='#1b7f3b','#b35c00'
fig('out/12_group_by_type.png','종류마다 묶는 방식이 정해져 있는 편이다','상자 하나가 라벨 하나입니다. 상자가 둘이면 초록과 노랑으로 그렸습니다.',[
('spur, mousebite: 가까워도 따로',"일관된 편",GN,[(two(102),'spur, 4픽셀 떨어짐: 따로 2개'),(two(34),'mousebite, 8픽셀 떨어짐: 따로 2개')]),
('conductor_foreign: 가까우면 하나로','일관된 편',GN,[(one(3982),'5픽셀 떨어짐: 하나로 1개'),(two(51),'20픽셀 떨어짐: 따로 2개')]),
('base_foreign: 가까우면 하나로','일관된 편',GN,[(one(622),'4픽셀 떨어짐: 하나로 1개'),(two(239),'12픽셀 떨어짐: 따로 2개')]),
('open: 비슷한데 다르게 묶음','사례가 적음',AM,[(one(1807),'10픽셀쯤 떨어짐: 하나로 1개'),(two(213),'10픽셀쯤 떨어짐: 따로 2개')]),
('mousebite가 길게 이어질 때','섞여 있음',AM,[(one(2344),'얕게 두 번 파임: 하나로 1개'),(two(64),'두 번 파임: 따로 2개')])])
k=pd.read_csv('scr_key.csv').merge(pd.read_csv('scr_count.csv'),on='no');print(k[k['count']>=4].assign(s=k.ix.map(B['size']))[['ix','s','gap_px']].sort_values('s').tail(12).to_string())
D=int(sys.argv[1]) if len(sys.argv)>1 else int(k[k['count']>=4].assign(s=k.ix.map(B['size'])).sort_values('s').ix.iloc[-3])
fig('out/7_rule_scratch.png','scratch도 대체로 거리에 따라 묶었다','상자 하나가 라벨 하나입니다. 상자가 둘이면 초록과 노랑으로 그렸습니다.',[
('촘촘하거나 가까우면 하나로','대체로 이렇다',GN,[(one(D),'잔 흠집이 촘촘함: 하나로 1개'),(one(2746),'25픽셀 떨어짐: 하나로 1개')]),
('멀면 따로, 그러나 예외가 있다','섞여 있음',AM,[(two(209),'60픽셀쯤 떨어짐: 따로 2개'),(one(107),'100픽셀쯤 떨어짐: 하나로 1개')])])

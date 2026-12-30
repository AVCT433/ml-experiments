# README 7-8 그림: 묶음 채점법이 인정한 것과 안 한 것 (Claude가 채운 라벨로 학습한 모델, 시드 42의 실제 답)
import sys
exec(open('consfig.py').read().split("GN,AM=")[0].replace("import sys\n","",1))
RD='#ff3030';ff2=ff
C_=[('0107865',[0,0,0,0],[[110,108,122,117],[110,123,122,132]],[110,108,124,132],'open: IoU 0.63','둘 다 찾은 것으로 인정',1),
('Y_001360',0,[[106,90,119,136],[108,61,118,84],[99,34,119,61]],[98,30,121,139],'mousebite: IoU 0.57','셋 다 찾은 것으로 인정',1),
('S_11873349',0,[[95,74,147,166],[168,0,212,64]],[93,0,215,166],'scratch: IoU 0.38','빈 곳이 넓어 인정 안 됨',0),
('S_10097171',0,[[x for x in map(float,bb(r))] for r in B[(B.image=='S_10097171')&(B.cls=='conductor_foreign')].itertuples()],[64,60,119,136],'conductor_foreign: IoU 0.61','큰 것과 작은 것 둘 다 인정',1)]
z,pad=520,36;W=2*z+3*pad;Hh=190+2*(z+112)+50;I=Image.new('RGB',(W,Hh),'white');d=ImageDraw.Draw(I)
d.text((pad,24),'묶어서 답해도 빈 곳이 적으면 맞음',font=ff(38,True),fill='#111');d.text((pad,82),'숫자는 모델 상자와 라벨 영역의 합의 IoU. 0.5 이상이면 인정',font=ff(24),fill='#444')
d.rectangle([pad,132,pad+34,156],outline='#00c060',width=6);d.text((pad+46,126),'라벨',font=ff(26),fill='#222');d.rectangle([pad+150,132,pad+184,156],outline=RD,width=6);d.text((pad+196,126),'모델의 답',font=ff(26),fill='#222')
for n,(img,_,gs,p_,h,c,ok) in enumerate(C_):
    A=gs+[p_];u=[min(b[0] for b in A),min(b[1] for b in A),max(b[2] for b in A),max(b[3] for b in A)];p,x0,y0,k=crop(im(img),u,z=z,m=12,mn=40);q=ImageDraw.Draw(p)
    box(q,[p_[0]-.6,p_[1]-.6,p_[2]+.6,p_[3]+.6],x0,y0,k,RD,5)
    for b in gs: box(q,b,x0,y0,k,'#00e060',4)
    x=pad+(n%2)*(z+pad);y=180+(n//2)*(z+112);I.paste(p,(x,y));d.text((x,y+z+6),h,font=ff(27,True),fill='#111');d.text((x,y+z+44),c,font=ff(26),fill=('#b3261e','#1b7f3b','#b35c00')[ok])
d.text((pad,Hh-42),'사진: DsPCBSD+ (Lv 외, 2024, CC BY 4.0)',font=ff(21),fill='#666');I.save('out/13_group_score.png');print(C_[3][2])

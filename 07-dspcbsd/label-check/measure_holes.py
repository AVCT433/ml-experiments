"""구멍이 원의 가장자리에서 얼마나 떨어져 있는지 sheet_1.jpg 에서 대략 잰다 (번호 1~17과, 같은 사진에서 정답에 적힌 구멍).
    python measure_holes.py <07 폴더> <확인 그림을 둘 폴더>     필요한 것: numpy, scipy, Pillow
값 = (원의 가장자리까지 남은 가장 짧은 거리) / (원의 반지름). 라벨 글씨가 구멍을 일부 가려서 정확한 값은 아니다. holes.png 로 원이 맞게 잡혔는지 볼 수 있다"""
import csv,sys,numpy as np
from PIL import Image,ImageDraw
D=sys.argv[1].rstrip('/')+'/'; O=sys.argv[2].rstrip('/')+'/'; S,PAD,HEAD=330,14,26; k=S/226
fp=[r for r in csv.DictReader(open(D+'label-check/fp_list.csv'))][:17]
gt=[r for r in csv.DictReader(open(D+'logs/boxes_rfdetr_s42.csv')) if r['cls']=='hole_breakout']
sh=np.asarray(Image.open(D+'label-check/sheet_1.jpg').convert('RGB')).astype(float)
yy,xx=np.mgrid[0:S,0:S]
a=np.linspace(0,2*np.pi,48,endpoint=False)
def fit(L,cx,cy,r0,r1,reach,bad,sign,pad=None):
    best=(-1e9,)
    for r in np.arange(r0,r1,1.):
        for dy in np.arange(-reach,reach+1,1.):
            for dx in np.arange(-reach,reach+1,1.):
                X,Y=cx+dx,cy+dy
                
                if pad is not None and (np.hypot(dx,dy)>.66*pad[3] or L[int(np.clip(Y,0,S-1)),int(np.clip(X,0,S-1))]>70): continue
                p=lambda q:((np.clip((Y+q*np.sin(a)).round().astype(int),0,S-1)),(np.clip((X+q*np.cos(a)).round().astype(int),0,S-1)))
                i,o=p(r-1.5),p(r+1.5); ok=~(bad[i]|bad[o])
                if ok.sum()<24: continue
                s=np.clip(sign*(L[o]-L[i])[ok],-20,60).mean()
                if s>best[0]: best=(s,X,Y,r)
    return best
out=[];tiles=[]
for n,f in enumerate(fp):
    c,r=n%5,n//5; x0=PAD+c*(S+PAD); y0=PAD+r*(S+HEAD+PAD)+HEAD; im=sh[y0:y0+S,x0:x0+S]; L=im.mean(2)
    items=[('FP',f)]+[('label',g) for g in gt if g['image']==f['image']]
    for kind,g in items:
        b=np.array([float(g[q]) for q in('x1','y1','x2','y2')])
        if kind=='label' and any(o['image']==f['image'] and o['kind']=='label' and np.allclose(o['b'],b) for o in out): continue
        W_,H_=b[2]-b[0],b[3]-b[1]; edge=min(W_,H_)/max(W_,H_)<.7; D_=max(W_,H_); bb=b.copy()
        if b[0]<2: bb[0]=bb[2]-D_
        elif b[2]>224: bb[2]=bb[0]+D_
        if b[1]<2: bb[1]=bb[3]-D_
        elif b[3]>224: bb[3]=bb[1]+D_
        B=bb*k; cx,cy=(B[0]+B[2])/2,(B[1]+B[3])/2; R=D_*k/2
        bad=np.zeros((S,S),bool); bad[:2]=bad[-2:]=True; bad[:,:2]=bad[:,-2:]=True
        if kind=='label':
            w=(im.min(2)>205)|((abs(im[...,0]-im[...,2])<12)&(L>60)&(L<150)); bad|=w&(yy<B[1]+20)
            from scipy.ndimage import binary_dilation; bad=binary_dilation(bad,iterations=1)
        if edge: out.append(dict(image=f['image'],kind=kind,b=b,no=n+1,edge=True)); continue
        pad=fit(L,cx,cy,R*.72,R*1.0,5,bad,-1); hole=fit(L,pad[1],pad[2],R*.22,R*.6,R*.62,bad,1,pad)
        m=(pad[3]-(np.hypot(hole[1]-pad[1],hole[2]-pad[2])+hole[3]))/pad[3]
        out.append(dict(image=f['image'],kind=kind,b=b,no=n+1,edge=False,m=m,off=np.hypot(hole[1]-pad[1],hole[2]-pad[2])/pad[3],s=(pad[0],hole[0])))
        q=Image.fromarray(im.astype('uint8')).crop((cx-38,cy-38,cx+38,cy+38)).resize((228,228),3); d=ImageDraw.Draw(q)
        for t,col in((pad,'cyan'),(hole,'lime')): X,Y,r=(t[1]-cx+38)*3,(t[2]-cy+38)*3,t[3]*3; d.ellipse([X-r,Y-r,X+r,Y+r],outline=col)
        d.text((4,212),f"#{n+1} {kind} m={m:.2f}",fill='yellow' ); tiles.append((kind,m,q))
tiles.sort(key=lambda t:(t[0],t[1])); W=9; g=Image.new('RGB',(W*230,230*(-(-len(tiles)//W))),'white')
for i,t in enumerate(tiles): g.paste(t[2],(i%W*230,i//W*230))
g.save(O+'holes.png')
for kd in('FP','label'): v=sorted(float(round(o['m'],2)) for o in out if o['kind']==kd and not o['edge']); print('네 실행이 모두 낸 FP' if kd=='FP' else '정답에 적힌 구멍',len(v),'개, 가운데값',round(float(np.median(v)),2),v,'| 너무 잘려서 뺀 것',sum(o['edge'] for o in out if o['kind']==kd))

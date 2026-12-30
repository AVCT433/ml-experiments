exec(open('sheets.py').read().split("import os;os.makedirs")[0])
import os
L=sorted(i for i in B[B.cls=='scratch'].image.unique() if os.path.exists(f'ph/{i}.jpg'));T=[]
for n,i in enumerate(L,1):
    I=im(i);z=440;k=z/max(I.size);p=I.resize((round(I.size[0]*k),round(I.size[1]*k)),Image.LANCZOS);d=ImageDraw.Draw(p)
    for r in GB[i].itertuples():
        if r.cls=='scratch': box(d,bb(r),0,0,k,'#00e060',2)
    C=Image.new('RGB',(z,z+22),'white');C.paste(p,(0,22));ImageDraw.Draw(C).text((3,0),f'{n} {i}',fill='black',font=F);T.append(C)
write(T,'sh/PH',cols=4,rows=4)

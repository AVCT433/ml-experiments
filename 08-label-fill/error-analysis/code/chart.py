import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':15,'axes.unicode_minus':False})
fig,ax=plt.subplots(1,2,figsize=(12,5.4),facecolor='white',gridspec_kw=dict(width_ratios=[4,5],wspace=.12))
D=[('회로가 복잡해도 거의 그대로','사진에 불량이 하나일 때, 회로 복잡도 4등분',['단순','','','복잡'],[92.6,91.2,92.7,91.1]),('불량끼리 붙어 있을수록 놓친다','가장 가까운 다른 불량까지의 거리(픽셀)',['겹침','5 이하','5~15','15~40','하나뿐'],[60.4,62.5,75.5,83.9,91.9])]
for a,(t,x,l,v) in zip(ax,D):
    a.bar(range(len(v)),v,width=.62,color='#2a78d6');a.set_ylim(0,108);a.set_yticks([]);a.set_xticks(range(len(v)),l);a.set_title(t,loc='left',fontsize=18,fontweight='bold',pad=14);a.set_xlabel(x,color='#52514e',labelpad=10)
    for i,q in enumerate(v): a.text(i,q+1.5,f'{int(q+.5)}%',ha='center',color='#0b0b0b')
    for s in('top','left','right'): a.spines[s].set_visible(False)
    a.spines['bottom'].set_color('#c3c2b7');a.tick_params(length=0)
fig.text(.125,-.09,'막대는 recall. Claude 검수 모델, 시험 사진 2,051장, 시드 2개 평균.',color='#52514e',fontsize=13)
fig.savefig('out/1_circuit_vs_crowding.png',dpi=130,bbox_inches='tight',pad_inches=.25)

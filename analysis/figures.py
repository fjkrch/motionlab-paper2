"""Rebuild all plots in vector PDF using analytical curves and reconstructed tables."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
out=ROOT/'tex'/'figures'
out.mkdir(exist_ok=True,parents=True)
B='#145D88';O='#C05226';G='#097D70';N='#172C3D';K='#526577';GREY='#CBD5DC'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'text.color':N,'xtick.color':N,'ytick.color':N,
'axes.edgecolor':GREY,'axes.labelcolor':N,'axes.titleweight':'bold','axes.titlepad':7,'axes.titlesize':8.9,
'axes.labelsize':8.1,'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,'xtick.major.size':2.2,
'ytick.major.size':2.2,'ytick.labelsize':7.6,'xtick.labelsize':7.6,'legend.fontsize':7.6,'legend.frameon':False,
'pdf.fonttype':42,'legend.handlelength':1.5,'lines.linewidth':1.55,'lines.markersize':4.5,'savefig.pad_inches':.025})
def sav(fig,k):
 fig.savefig(out/(k+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None});plt.close(fig)
def grid(a,axis='x'):
 a.grid(axis=axis,color='#DFE6E9',linewidth=.6)
def zero(a):a.axvline(0,color=N,lw=.75,ls='--')
def dot(a,y,row,c=B,m='o',s='mean',lo='lo',hi='hi',lab=None,ms=4.3):
 a.errorbar(row[s],y,xerr=[[row[s]-row[lo]],[row[hi]-row[s]]],fmt=m,color=c,capsize=2,elinewidth=1.1,capthick=1,ms=ms,label=lab)
def file(f):return pd.read_csv(ROOT/(f+'.csv'))
def axes(w,h,r,xtop=.9,bot=.22,gap=.35):
 fig,ax=plt.subplots(1,len(r),figsize=(w,h),gridspec_kw={'width_ratios':r})
 fig.subplots_adjust(left=.06,right=.985,bottom=bot,top=xtop,wspace=gap)
 return fig,ax
def title(a,t):a.set_title(t,loc='left')
# 1. Stationary extensions of the finite input covariance and finite dependency sets.
fig,(a,b,c)=axes(7.15,2.12,[1,1,1.15],.84,.215,.34)
w=np.linspace(0,np.pi,1601)
for v,label,col,ls in [(1+.1*np.cos(2*w)+.6*np.cos(3*w),'$I+H$',B,'-'),(1-.1*np.cos(2*w)-.6*np.cos(3*w),'$I-H$',O,'--'),(.84/(1.16-.8*np.cos(w)),'AR(.4)',K,':')]:
 a.plot(w/np.pi,v,label=label,color=col,ls=ls)
 u=v*(2-2*np.cos(w))**3
 b.plot(w[1:]/np.pi,np.cumsum((u[:-1]+u[1:])/3200),ls=ls,color=col)
a.set_ylim(0,2.52); b.set_ylim(0,22);b.set_yticks([0,5,10,15,20])
a.legend(loc='upper right',borderaxespad=0,handletextpad=.4,labelspacing=.24,ncol=1,fontsize=6.8)
for ax in [a,b]:
 ax.set_xlabel(r'Frequency  $\omega/\pi$',labelpad=2);ax.set_xlim(0,1);ax.set_xticks([0,.25,.5,.75,1],['0','.25','.5','.75','1']);grid(ax,'y')
title(a,'a   Input spectrum');title(b,'b   Cumulative $Q_3$');title(c,'c   One fixed network')
b.text(.85,19.25,'20',fontsize=7.5,ha='right',va='center');b.text(.96,3.7,'9.792',fontsize=7.5,ha='right',color=K)
c.set_xlim(-9.1,9.1);c.set_ylim(-.24,5);c.axis('off')
c.text(0,4.84,'Same draw for both signs',ha='center',va='top',size=7.8)
c.text(0,4.05,'and both masks',ha='center',va='top',size=7.8)
for r,y,col in [(1,2.55,B),(8,.9,O)]:
 for j in range(-8,9):
  c.add_patch(Rectangle((j-.42,y-.24),.84,.48,facecolor=(N if j==0 else col) if abs(j)<=r else '#DDE5EB',edgecolor='none'))
 c.text(-8.65,y-.45,'Radius '+str(r),size=7.9,color=col,va='top',weight='bold')
 c.text(8.65,y-.45,str(2*r+1)+' sites',size=7.9,color=col,va='top',ha='right')
sav(fig,'probe')
# 2. Arm means, separate magnitude scales for the two targets.
arms=file('paired/tables/mixed_arms')
fig,(a,b)=axes(6.95,2.64,[1,1],.85,.225,.16)
for ax,aa,name,xlim in [(a,.8,'a   Smooth target',(-13,7)),(b,-.8,'b   Alternating target',(-67,-16))]:
 title(ax,name);grid(ax)
 if aa>0:zero(ax)
 labels=[]
 for i,(m,j) in enumerate([('flow','conv'),('flow','transformer'),('ddpm','conv'),('ddpm','transformer')]):
  for ii,pp in enumerate([.2,.8]):
   v=arms[(arms.a==aa)&(arms.method==m)&(arms.arch==j)&(arms.p==pp)].sort_values('radius')
   y=7-(2*i+ii)-i*.33;labels.append((y,('Flow' if m=='flow' else 'DDPM')+(' conv' if j=='conv' else ' attn')+'   .'+str(int(pp*10))))
   ax.plot(v['mean'],[y]*2,color=GREY,lw=1.4)
   for (_,row),co,mk in zip(v.iterrows(),[B,O],['o','s']):dot(ax,y,row,co,mk)
 ax.set_xlim(xlim);ax.set_yticks([k[0] for k in labels],[k[1] if ax==a else '' for k in labels])
 ax.set_ylim(-1.65,7.8);ax.set_xlabel('Response $Y$ (pp)',labelpad=2)
 if aa<0:ax.set_xticks([-60,-50,-40,-30,-20])
 else:ax.set_xticks([-12,-8,-4,0,4])
ax.legend([Line2D([],[],marker=m,color=c,ls='') for m,c in [('o',B),('s',O)]],['Radius 1','Radius 8'],ncol=2,loc='upper center',bbox_to_anchor=(-.1,-.25),borderpad=0)
sav(fig,'crossing')
# 3. Linear comparisons & root residuals.
fig,(a,b)=axes(6.8,2.45,[1.18,1],.85,.235,.55)
title(a,'a   Smooth target, Flow');title(b,'b   Error of the covariance root')
f=file('roots/results/root_effects')
l=file('roots/results/linear_population')
af=file('roots/results/affine_effects')
cats=['Kernel 1, 8','Kernel 2, 16','Affine conv','Neural conv','Neural attn']
for ax in (a,b):grid(ax);zero(ax)
for i,e in enumerate(['M','J']):
 yy=np.arange(5)[::-1]+.135-.27*i
 col,mk=[(B,'o'),(O,'s')][i]
 for y,r in zip(yy[:2],[1,2]):a.plot(float(l[(l.a==.8)&(l.short==r)][e].iloc[0]),y,color=col,marker=mk,ls='')
 row=af[(af.a==.8)&(af.effect==e)].iloc[0]
 for y,what in zip(yy[2:],['affine','neural_conv','neural_attn']):dot(a,y,row,col,mk,what,what+'_lo',what+'_hi',e if y==yy[2] else None)
 for j,(aa,crop) in enumerate([(.8,0),(.8,8),(-.8,0),(-.8,8)]):
  row=f[(f.a==aa)&(f.crop==crop)&(f.method=='all')&(f.arch=='all')&(f.effect==e)].iloc[0]
  dot(b,3-j+.12-.24*i,row,col,mk,'residual','residual_lo','residual_hi')
a.set_yticks(range(4,-1,-1),cats);a.set_ylim(-.6,4.65);a.set_xlim(-10,12);a.set_xticks([-8,-4,0,4,8,12]);a.set_xlabel('Effect (pp)')
a.legend(ncol=2,loc='upper left',bbox_to_anchor=(.13,-.27),borderaxespad=0)
b.set_yticks(range(3,-1,-1),['Smooth','  cropped','Alternating','  cropped']); b.set_ylim(-.55,3.5);b.set_xlim(-2.1,.2);b.set_xlabel('Measured $-$ predicted (pp)')
sav(fig,'linear')


r=file('paired/tables/routes_effects')
fig,(a,b)=axes(6.85,2.24,[1,1.28],.86,.23,.44)
title(a,'a   Access and destination');title(b,'b   Reassigning mass within each sign')
for axis,names,labels in [(a,['W-R','W-S','S-R'],['W − R','W − S','S − R']),(b,['W-Wperm','S-Sperm','I_perm'],['W − W′','S − S′','Difference'])]:
 grid(axis);zero(axis)
 for i,k in enumerate(names):
  for j,(p,col,mk) in enumerate([('0.2',B,'o'),('0.8',O,'s'),('pooled',K,'D')]):
   row=r[(r.a>.0)&(r.method=='all')&(r.group=='five')&(r.p==p)&(r.endpoint==k)].iloc[0]
   dot(axis,2-i+.22-.22*j,row,col,mk,lab=['20%','80%','Pooled'][j] if i==0 else None)
 axis.set_yticks([2,1,0],labels)
 axis.set_ylim(-.55,2.53);axis.set_xlabel('Response difference (pp)',labelpad=1.4)
a.set_xticks([-5,0,5,10,15,20,25]);b.set_xticks([-4,-2,0,2,4])
a.legend(ncol=3,loc='upper left',bbox_to_anchor=(.68,-.28),borderaxespad=0)
sav(fig,'attention')
p=file('noise/forecasts');p=p[(p.cohort=='old')&(p.draws==4096)]
fig,(a,b)=axes(6.75,2.23,[1,1],.855,.24,.24)
title(a,'a   Measured absolute error');title(b,'b   Estimated latent squared error')
for ax,metric in [(a,'MAE'),(b,'split_mse')]:
 grid(ax)
 for i,k in enumerate(['Far','Nonstationary','Far+Nonstationary']):
  for j,(m,label,col,mk) in enumerate([('ridge_map','Ridge',B,'o'),('quadratic','Quadratic',O,'s'),('zero','Zero',K,'D')]):
   row=p[(p.family==k)&(p.method==m)&(p.metric==metric)].iloc[0]
   dot(ax,2-i+.22-.22*j,row,col,mk,'estimate',lab=label if i==0 else None)
 ax.set_yticks([2,1,0],['Far','Nonstationary','Primary 50'] if ax==a else ['']*3)
 ax.set_ylim(-.49,2.48)
b.set_xlim(-.012,.064);b.set_xlabel('Split product (pp²)',labelpad=2);a.set_xlabel('MAE (pp)',labelpad=2);zero(b)
b.set_xticks([0,.02,.04,.06]);a.set_xticks([.18,.20,.22,.24,.26])
a.legend(ncol=3,loc='upper left',bbox_to_anchor=(.49,-.28),borderaxespad=0)
sav(fig,'forecast')
m=file('sensor/results/motion')
fig,(a,b,c)=axes(6.8,2.2,[1.5,1,1],.83,.24,.23)
for ax in (a,b,c):grid(ax);zero(ax)
for y,(me,ar) in enumerate([('ddpm','transformer'),('ddpm','conv'),('flow','transformer'),('flow','conv')]):
 row=m[(m.method==me)&(m.arch==ar)].iloc[0]
 dot(a,y+.13,row,B,'o',lab='Pooled' if y==0 else None)
 dot(a,y-.13,row,O,'s','local','local_lo','local_hi',lab='Mean of ratios' if y==0 else None)
 for ax,k in [(b,'psd'),(c,'peak')]:dot(ax,y,row,G,'o',k,k+'_lo',k+'_hi')
for ax in [a,b,c]:
 ax.set_ylim(-.52,3.48)
 ax.set_yticks(range(4),['DDPM attn','DDPM conv','Flow attn','Flow conv'] if ax==a else ['']*4)
a.set_xlim(-63,25);a.set_xticks([-60,-40,-20,0,20]);a.set_xlabel('Reduction (%)');b.set_xlabel('Error change (dB)');c.set_xlabel('Error change (pp)')
a.legend(ncol=2,loc='upper left',bbox_to_anchor=(.5,-.29),borderaxespad=0)
title(a,'a   Output roughness');title(b,'b   Log spectrum');title(c,'c   Exceedances')
sav(fig,'motion')



# Matched audit changes by seed and cell. The ordinate is the per-fit mask contrast.
f=file('roots/results/audit_seed')
z=f.pivot(index=['a','method','arch','seed','p'],columns='radius',values=['rel_cov_pct','Y'])
sc=pd.DataFrame(dict(x=z.rel_cov_pct[1]-z.rel_cov_pct[8],y=z.Y[8]-z.Y[1])).reset_index()
fig,ax=axes(6.72,2.62,[1,1],.86,.26,.27)
for a,tgt,tit in zip(ax,[.8,-.8],['a   Smooth target','b   Alternating target']):
 w=sc[sc.a==tgt]
 grid(a,'both');title(a,tit)
 a.axhline(0,lw=.7,color=N,ls='--')
 for p,col,mark in [(.2,B,'o'),(.8,O,'^')]:
  u=w[w.p==p]
  a.scatter(u.x,u.y,color=col,s=10 if p==.2 else 15,marker=mark,alpha=.53,edgecolors='none')
  for k,g in u.groupby(['method','arch']):
   a.scatter(g.x.mean(),g.y.mean(),s=42 if p==.2 else 51,marker=mark,edgecolors=N,linewidths=.7,color=col)
 a.set_xlabel('Reduction in covariance error (pp)')
 a.set_xlim(min(-3,w.x.min()-1),w.x.max()+2)
 a.set_ylabel('Widening effect (pp)')
fig.legend([Line2D([0],[0],marker=m,color=c,linestyle='none',markersize=5) for m,c in [('o',B),('^',O)]],['Wide training 20%','Wide training 80%'],ncol=2,loc='lower center',bbox_to_anchor=(.51,-.04))
sav(fig,'fidelity')


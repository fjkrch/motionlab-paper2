"""Rebuild the two new vector figures and the supplemental table rows."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import argparse
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=base/'tex');args=p.parse_args()
d=args.out
figs=d/'figures'; figs.mkdir(exist_ok=True,parents=True)
tab=d/'tables'; tab.mkdir(exist_ok=True,parents=True)
blue='#155F87';orange='#C05226';green='#087763';ink='#172C3D';grid='#d9e1e6';grey='#b8c8d4'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,
'axes.titleweight':'bold','axes.titlesize':9,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,
'xtick.labelsize':7.3,'ytick.labelsize':7.3,'axes.spines.top':False,'axes.spines.right':False,
'axes.edgecolor':grid,'legend.frameon':False,'legend.fontsize':7.5,'axes.axisbelow':True})
def plot(fig,k):
 fig.savefig(figs/(k+'.pdf'),bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None})
 if k == 'bank':
  fig.savefig(figs/'bank.png',dpi=210,bbox_inches='tight',pad_inches=.035,facecolor='white')
 plt.close(fig)
def rows(k,lines):
 (tab/(k+'.tex')).write_text('\n'.join(' & '.join(x)+r' \\' for x in lines)+'\n',encoding='utf8')
def ci(x,k='mean',l='lo',h='hi',n=2):
 return '$%.*f\\;[%.*f,%.*f]$'%(n,x[k],n,x[l],n,x[h])
z=pd.read_csv(base/'results/directions.csv').query("cohort=='old'")
fig,ax=plt.subplots(2,4,figsize=(7.14,2.82),sharey=True,sharex=True)
fig.subplots_adjust(left=.075,right=.987,bottom=.247,top=.795,wspace=.115,hspace=.48)
for i,(a,n) in enumerate([(.8,'Smooth'),(-.8,'Alternating')]):
 for j,(fam,title) in enumerate(zip(['mixed','long','far','nonstationary'],['Mixed','Long','Far','Nonstationary'])):
    v=z[(z.a==a)&(z.family==fam)].sort_values('direction0')
    x=np.arange(1,26);g=ax[i,j]
    if not i:g.set_title(title,pad=16)
    g.set_ylim(0,8.7);g.set_xlim(.35,25.65);g.set_xticks([1,5,10,15,20,25])
    g.set_yticks([0,4,8]);g.tick_params(length=2,pad=2)
    if not j:g.set_ylabel(n,labelpad=3,fontweight='bold')
    g.grid(axis='y',color=grid,lw=.5)
    g.bar(x,v.crossing_cells,color=grey,width=.82)
    g.bar(x,v.half_stable,color=blue if not i else orange,width=.82)
    for k in x[v.crossing_cells.to_numpy()==8]:
        g.plot(k,8.36,marker='D',ms=2.45,color=ink,clip_on=False)
    g.text(.99,1.075,'All eight: %d / 25'%v.all_crossing.sum(),ha='right',va='bottom',fontsize=7.25,transform=g.transAxes)
fig.text(.53,.098,'Direction within family',ha='center')
fig.legend([Patch(color=blue),Patch(color=orange),Patch(color=grey),Line2D([],[],marker='D',color=ink,ms=3,ls='none')],
 ['Stable, smooth','Stable, alternating','Other observed crossings','All eight cells'],loc='lower center',ncol=4,bbox_to_anchor=(.516,-.027),handlelength=1.2,columnspacing=1.45)
plot(fig,'bank')
ops=pd.read_csv(base/'results/operators.csv')
rec=pd.read_csv(base/'recolor/recolor_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(7.08,2.55))
fig.subplots_adjust(left=.127,right=.985,bottom=.29,top=.817,wspace=.46)
a,b=ax
for g in ax:
 g.grid(axis='x',color=grid,lw=.65);g.axvline(0,color=ink,ls='--',lw=.75)
 g.tick_params(length=2)
def dot(g,v,y,col,k,l,h,s):
 g.errorbar(v[k],y,xerr=[[v[k]-v[l]],[v[h]-v[k]]],fmt=s,ms=4.1,color=col,elinewidth=1.15,capsize=2,capthick=.9)
a.set_title('a   Convolution minus attention',loc='left',pad=8)
for i,m in enumerate(['flow','ddpm','pooled']):
 for k,y,c,mk in [('M20',.118,blue,'o'),('M80',-.118,orange,'s')]:
    r=ops[(ops.a==.8)&(ops.method==m)&(ops.contrast==k)].iloc[0]
    dot(a,r,2-i+y,c,'mean','lo','hi',mk)
a.set(xlim=(-5,3.45),ylim=(-.45,2.45),xlabel='Difference in widening (pp)')
a.set_yticks([0,1,2],['Pooled','DDPM','Flow'])
b.set_title('b   Recoloring the outputs',loc='left',pad=8)
for i,key in enumerate(['mixed_r1','mixed_r8']):
 r=rec[(rec.target=='smooth')&(rec['sample']==key)&(rec.endpoint=='Y_pp')].iloc[0]
 for k,y,c,mk in [('pre',.10,blue,'o'),('post',-.10,orange,'s')]:dot(b,r,1-i+y,c,k,k+'_lo95',k+'_hi95',mk)
b.set(xlim=(-8.7,6.25),ylim=(-.37,1.37),xlabel='Signed response (pp)')
b.set_yticks([0,1],['Radius 8','Radius 1'])
for g,labels in [(a,['20% wide','80% wide']),(b,['Native','Recolored'])]:
 g.legend([Line2D([],[],marker=m,color=c,ms=4,ls='none') for m,c in [('o',blue),('s',orange)]],labels,
           loc='upper center',bbox_to_anchor=(.5,-.31),ncol=2,handlelength=1.0,columnspacing=1.1)
plot(fig,'comparisons')
vals=[]
for aa in [.8,-.8]:
 for m,label in [('flow','Flow'),('ddpm','DDPM'),('pooled','Pooled')]:
    v=ops[(ops.method==m)&(ops.a==aa)].set_index('contrast')
    vals.append(['$%.1f$'%aa,label]+[ci(v.loc[k]) for k in ['M20','M80','M']])
rows('operators',vals)
vals=[]
for aa in [.8,-.8]:
 for m,label in [('flow','Flow'),('ddpm','DDPM'),('pooled','Pooled')]:
    v=ops[(ops.method==m)&(ops.a==aa)].set_index('contrast')
    vals.append(['$%.1f$'%aa,label]+[ci(v.loc[k]) for k in ['T','J']])
rows('operatorj',vals)
vals=[]
for k,nt in [('smooth','Smooth'),('alternating','Alternating')]:
 for q,l in [('M_pp','M'),('T_pp','T'),('J_pp','J')]:
    v=rec[(rec.target==k)&(rec['sample']=='mixed')&(rec.endpoint==q)].iloc[0]
    vals.append([nt,'$'+l+'$','$%.3f$'%v.pre,ci(v,'post','post_lo95','post_hi95',3),ci(v,'change','change_lo95','change_hi95',3)])
rows('recolor',vals)
a=pd.read_csv(base/'results/direction_summary.csv')
vals=[]
for aa,n in [(.8,'Smooth'),(-.8,'Alternating')]:
 for k,l in [('mixed','Mixed'),('long','Long'),('far','Far'),('nonstationary','Nonstationary'),('all','All')]:
    row=a[(a.cohort=='old')&(a.a==aa)&(a.family==k)].iloc[0]
    vals.append([n,l]+[str(int(row[t])) for t in ['directions','any_cell','all_cells','all_stable','pooled','pooled_stable','cells','cells_stable']])
rows('frequency_bank',vals)


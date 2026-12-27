"""Generate all numerical LaTeX rows from replay tables."""
from pathlib import Path
import pandas as pd
base=Path(__file__).resolve().parent
out=base/'tex/tables';out.mkdir(exist_ok=True,parents=True)
def save(n,rows):
 (out/(n+'.tex')).write_text('\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n',encoding='utf8')
def rd(k):return pd.read_csv(base/(k+'.csv'))
def math(x):return '$'+str(x)+'$'
def pt(x,d=2):return math(format(x,'.%df'%d))
def ci(row,d=2,k='mean',pre=''):
 f='.%df'%d
 return math(format(row[k],f)+r'\;['+format(row[pre+'lo'],f)+','+format(row[pre+'hi'],f)+']')
def get(f,**kv):
 for k,v in kv.items():f=f[f[k]==v]
 assert len(f)==1,kv
 return f.iloc[0]
a=rd('paired/tables/mixed_arms');b=rd('paired/tables/mixed_primary')
g=rd('paired/tables/mixed_effects');e=rd('roots/results/root_effects')
af=rd('roots/results/affine_effects');l=rd('roots/results/linear_population')
mnames=[('flow','Flow'),('ddpm','DDPM')];cnames=[('conv','Conv'),('transformer','Attn')]
save('primary',[[math(k)]+[ci(get(b,a=aa,endpoint=k))for aa in [.8,-.8]] for k in 'MTJ'])
save('robust',[[pt(aa,1),math(k),pt(s.raw_mean,4),ci(s,3,'mean','boot_'),pt(w.min(),3),pt(w.max(),3)] for aa in [.8,-.8] for k in 'MTJ' for s in [get(b,a=aa,endpoint=k)] for w in [g[(g.scope=='omit')&(g.a==aa)&(g.endpoint==k)]['mean']]])
rows=[]
for m,mn in mnames:
 for c,cn in cnames:
  for p in [.2,.8]:
   h=[get(a,a=.8,method=m,arch=c,p=p,radius=r) for r in [1,8]]
   assert h[0].hi<0<h[1].lo
   rows.append([mn,cn,str(p),ci(h[0]),ci(h[1]),pt(h[0].raw_mean,3),pt(h[1].raw_mean,3)])
save('arms',rows)
rows=[];roots=[]
keys=['short20','wide20','short80','wide80','M20','M80','M','T','J']
for aa in [.8,-.8]:
 for mm,nn in mnames:
  for cc,kk in cnames:
   sub=e[(e.a==aa)&(e.arch==cc)&(e.method==mm)]
   z=sub[sub.crop==0].set_index('effect')
   if aa==.8:assert ((z.loc[keys[:4],'predicted']*[-1,1,-1,1])>0).all()
   rows.append([pt(aa,1),nn,kk]+[pt(z.loc[k,'measured']) for k in keys])
   for k in ['M','J']:
    t=sub[sub.effect==k].set_index('crop')
    roots.append([pt(aa,1),nn+' '+kk,math(k)]+sum([[pt(t.loc[i,'predicted']),ci(t.loc[i],2,'residual','residual_')] for i in [0,8]],[]))
 for radius in [1,2]:
  z=get(l,a=aa,short=radius)
  rows.append([pt(aa,1),'Kernel',str(radius)+','+str(radius*8)]+[pt(z[k])for k in keys])
 z=af[af.a==aa].set_index('effect')
 rows.append([pt(aa,1),'Affine','Conv']+[pt(z.loc[k,'affine'])for k in keys])
save('linear',rows);save('roots',roots)
rows=[]
for aa in [.8,-.8]:
 for k in ['M','J']:
  for crop in [0,8]:
   s=get(e,a=aa,effect=k,crop=crop,method='all',arch='all')
   rows.append([pt(aa,1),math(k),str(crop),pt(s.measured),pt(s.predicted),pt(s.audit_predicted),ci(s,2,'residual','residual_'),pt(s.rmse),pt(s.rmse_zero)])
save('crop',rows)
r=rd('paired/tables/routes_effects')
for name,eps in [('route',['W-R','W-S','S-R']),('shuffle',['W-Wperm','S-Sperm','I_perm'])]:
 rows=[]
 for m,mn in mnames+[('all','Both')]:
  for p in ['0.2','0.8','pooled']:
   v=r[(r.group=='five')&(r.a==.8)&(r.p==p)&(r.method==m)].set_index('endpoint')
   rows.append([mn,p]+[ci(v.loc[k]) for k in eps])
 save(name,rows)
p=rd('noise/forecasts');p=p[(p.cohort=='old')&(p.draws==4096)]
main='Far+Nonstationary'
rows=[]
for key,name,data in [('zero','Zero','None'),('ridge_map','Ridge','Triple'),('quadratic','Quadratic','Triple'),('achieved_root','Root','Outputs'),('convolution','Conv','Triple'),('unpenalized','OLS quad.','Triple'),('score_cv','Score CV','Triple'),('pathwise','Pathwise','Gradient')]:
 v=p[p.method==key].set_index(['family','metric'])
 rows.append([name,data]+[pt(v.loc[idx,'estimate'],4) for idx in [(main,'MAE'),('All','MAE'),(main,'raw_MAE')]])
save('forecast',rows)
n=rd('noise/noise');k=n[n.cohort=='old'].set_index(['family','metric'])
rows=[]
for f in ['Mixed','Long','Far','Nonstationary',main]:
 v=p[(p.metric=='split_mse')&(p.family==f)].set_index('method')
 rows.append(['Primary 50' if f==main else f]+[pt(k.loc[(f,q),'estimate'],4)for q in ['signal2','noise2']]+[pt(k.loc[(f,'SNR'),'estimate'],3)]+[ci(v.loc[q],4,'estimate') for q in ['ridge_map','quadratic']])
save('noise',rows)
f=rd('sensor/results/har_activities').set_index('label')
save('har',[[nm]+[pt(f.loc[q,j],4) for j in ['Q_intact','D_intact','Q_surrogate','D_surrogate']]+[pt(f.loc[q,j],2) for j in ['G_intact','G_surrogate','contrast']] for q,nm in zip(['wlk','ups','dws','sit','std','lay'],['Walking','Upstairs','Downstairs','Sitting','Standing','Lying'])])
t=rd('sensor/results/libero')
save('robot',[[mn,math(direction),ci(s,2,'effect')]+[pt(s[k]) for k in ['score','zero','scalar','ridge','other','scene_r']] for direction in ['H','A'] for m,mn in [('smol','SmolVLA'),('pi',r'$\pi_0$')] for s in [get(t,model=m,direction=direction)]])


s=rd('roots/results/audit_arm')
tt=[]
for aa in [.8,-.8]:
 for m,name in mnames:
  for c,cn in cnames:
   for p1 in [.2,.8]:
    for b in [1,8]:
     v=get(s,a=aa,p=p1,radius=b,arch=c,method=m)
     tt.append([pt(aa,1),name,cn,str(p1),str(b),pt(v.Y),pt(v.cal_root),pt(v.audit_root),pt(v.white_q_ratio,3),pt(v.rel_cov_pct),pt(v.gap_pct)])
save('audit',tt)
tt=[]
for grp,gn in [('WR','Two'),('five','Five')]:
 for m,name in mnames:
  for p1 in ['0.2','0.8']:
   v=r[(r.group==grp)&(r.a==.8)&(r.p==p1)&(r.method==m)].set_index('endpoint')
   tt.append([gn,name,p1]+[pt(v.loc[k,'mean']) for k in 'WRS']+[ci(v.loc[k]) for k in ['W-S','S-R']])
save('dest',tt)


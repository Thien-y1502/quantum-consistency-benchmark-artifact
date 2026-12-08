"""Recreate publication plots from P6 exported tables; no simulation or training."""
from __future__ import annotations
import io, json, zipfile, hashlib, csv, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parents[1]
fig=root/'figures';fig.mkdir(parents=True,exist_ok=True)
data=Path(__file__).resolve().parent
with open(data/'p6_results_frozen.json') as f: res=json.load(f)
p2=pd.read_csv(data/'p2_eval.csv')
p3=pd.read_csv(data/'p3_eval.csv')
eq=pd.read_csv(data/'p3_equivariance.csv')
ctrl=pd.read_csv(data/'p4_control_units.csv')
blue='#24658d';orange='#b75b32';green='#36856a';purple='#7b6ca8';grey='#59646e'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(name, figobj):
    for ext in ('pdf','svg','png'): figobj.savefig(fig/f'{name}.{ext}',dpi=320 if ext=='png' else None,bbox_inches='tight',facecolor='white')
    plt.close(figobj)

def tidy(s):return s.replace(' (W8,dM2)','').replace(' (W8,dM1)','').replace(' (W1,dM1)','').replace(' (W1,dM2)','')
# T2b exact group mean of the stored evaluation errors; penalty constructed exactly as p6bench.py.
r1=p2[(p2.regime=='R1')&(p2.split=='test')];m1=sorted(r1.model.unique())
td={m:float(r1[r1.model==m].td_all.mean()) for m in m1}
pen={}
for m in m1:
 sub=r1[r1.model==m];dd=p2[(p2.regime=='R1')&(p2.model==m)&(p2.split=='d2_test')]
 cn=-min(0.,float(dd.choi_min.min())) if dd.choi_min.notna().any() else 0.
 ld=float(dd.linearity_defect_max.mean()) if dd.linearity_defect_max.notna().any() else 0.
 pen[m]=float(sub.invalid_frac.mean())+ld/2+cn
models3=['GQIN','GQIN-noT','QIN-noneq','CanonGNN','MPNN','MeanField']
td3={m:float(p3[(p3.model==m)&(p3.split=='test')].td.mean()) for m in models3}
pen3={m:float(p3[(p3.model==m)&(p3.split=='test')].invalid_frac.mean())+float(eq[eq.model==m].equiv_err_max.mean()) for m in models3}
figobj,axes=plt.subplots(1,2,figsize=(10.3,4.3),gridspec_kw={'wspace':0.45})
for ax,models,tdx,penx,name in [(axes[0],m1,td,pen,'Spin-boson, T2b'),(axes[1],models3,td3,pen3,'Gauge-ring, T3')]:
 r0={m:i+1 for i,m in enumerate(sorted(models,key=lambda m:tdx[m]))};r1x={m:i+1 for i,m in enumerate(sorted(models,key=lambda m:tdx[m]+penx[m]))}
 for j,m in enumerate(models):
  c=orange if m=='Free-linear (W8,dM2)' else (blue if m in ['CPTP-ME (W8,dM2)','GQIN'] else '#81919e')
  ax.plot([0,1],[r0[m],r1x[m]],color=c,lw=1.35 if c in (orange,blue) else 0.8,marker='o',ms=4.0,alpha=.95)
  ax.text(-0.045,r0[m],tidy(m),va='center',ha='right',fontsize=7.1,color=c)
  ax.text(1.04,r1x[m],tidy(m),va='center',ha='left',fontsize=7.1,color=c)
 ax.set_xlim(-0.65,1.67);ax.set_ylim(len(models)+.5,.5);ax.set_xticks([0,1],['TD-only','TD + consistency']);ax.set_yticks(range(1,len(models)+1));ax.set_ylabel('Rank (lower is better)');ax.set_title(name,loc='left',fontweight='normal',pad=12);ax.tick_params(axis='y',length=0,labelleft=False)
 ax.spines['bottom'].set_visible(False);ax.spines['left'].set_visible(False);ax.axvline(0,color='#e1e5e8',lw=.6,zorder=0);ax.axvline(1,color='#e1e5e8',lw=.6,zorder=0)
figobj.subplots_adjust(left=.2,right=.78)
save('figure_rankings',figobj)
# Associate paired samples from stored eval files: no fitting/line implied.
a=p2[(p2.regime=='R2')&(p2.split=='d2_test')].copy(); a['x']=a.linearity_defect_max;a['y']=a.td_unseen-a.td_tomo
b0=p2[(p2.regime=='R1')&(p2.split=='test')].set_index(['model','seed']);b1=p2[(p2.regime=='R1')&(p2.split=='ood_lambda')].set_index(['model','seed']);idx=b0.index.intersection(b1.index);b=pd.DataFrame({'x':b0.loc[idx].invalid_frac,'y':b1.loc[idx].td_all-b0.loc[idx].td_all,'model':[x[0] for x in idx]})
c0=p3[p3.split=='test'].set_index(['model','seed']);c1=p3[p3.split=='testg'].set_index(['model','seed']); e=eq.set_index(['model','seed']);idx=c0.index.intersection(c1.index).intersection(e.index);c=pd.DataFrame({'x':e.loc[idx].equiv_err_max,'y':c1.loc[idx].td-c0.loc[idx].td,'model':[x[0] for x in idx]})
d=ctrl.copy().rename(columns={'invalid_frac':'x','G':'y'})
sets=[(a,'T2a: initial-state transfer','Linearity defect','Unseen-state excess error','T2a_rq2_lindefect_vs_unseen_excess'),(c,'T3: local-frame transfer','Maximum equivariance error','Gauge-shift excess error','T3_rq2_equiv_vs_gauge_excess'),(d,'T4: control exploitation','Invalid-state fraction','Surrogate exploitation gap','T4_rq2_invalid_vs_exploitation_gap'),(b,'T2b: bath coupling OOD','Invalid-state fraction','Coupling-shift excess error','T2b_rq2_invalid_vs_ood_excess')]
f,ax=plt.subplots(2,2,figsize=(10,7.4),constrained_layout=True)
for axy,(df,title,xlab,ylab,key) in zip(ax.flat,sets):
 distinct=sorted(df['model'].dropna().unique());colors=[blue,orange,green,purple,grey,'#8b8b8b','#6aa5ab','#ce9a63','#715b9a']
 for i,m in enumerate(distinct):
  q=df[df['model']==m]
  axy.scatter(q.x,q.y,color=colors[i%len(colors)],s=27,marker=['o','s','^','D','v'][i%5],alpha=.85,edgecolors='white',linewidths=.35,label=tidy(m))
 rho,lo,hi,n=res[key];axy.set_title(title,loc='left');axy.set_xlabel(xlab);axy.set_ylabel(ylab)
 axy.text(.03,.97,rf'$\rho_s={rho:.2f}$, $n={n}$'+'\n'+rf'95% bootstrap interval [{lo:.2f}, {hi:.2f}]',transform=axy.transAxes,va='top',fontsize=7.5,bbox=dict(boxstyle='round,pad=.3',fc='white',ec='#d4dadd',alpha=.95))
 axy.axhline(0,color='#abb5bd',lw=.6,ls=':')
 axy.legend(loc='best',frameon=False,ncol=2,fontsize=6.5)
save('figure_associations',f)
# comparison of fidelity and transient skill: observed aggregates, no invented points.
f,ax=plt.subplots(1,3,figsize=(10.8,3.65),gridspec_kw={'wspace':.48})
for axi,key,title in [(ax[0],'T2_rq3_trivial','T2b spin-boson'),(ax[1],'T1_spin_R1_rq3','T1-spin XXZ ring'),(ax[2],'T1_device_lagos_rq3','T1-device circuits')]:
 rows=res[key];r=pd.DataFrame(rows);r['label']=r.model.apply(tidy)
 # show all models as light dots; label selected cases
 axi.scatter(r.fidelity_all if 'fidelity_all' in r else r.fidelity,r.transient_skill,s=33,alpha=.8,c='#7ca5bc',zorder=2)
 for _,rec in r.iterrows():
  x=rec.get('fidelity_all',rec.get('fidelity')); y=rec.transient_skill
  if rec['model'] in ('Exact steady state','CPTP-ME (W8,dM2)','Transformer','NODE-MPNN','MPNN','Persistence'):
   is_oracle=rec['model']=='Exact steady state'
   is_best=rec['model'] in ('CPTP-ME (W8,dM2)','Transformer','NODE-MPNN')
   col=orange if is_oracle else (blue if is_best else grey)
   axi.scatter([x],[y],s=45,color=col,zorder=3)
   if is_oracle:
    axi.annotate('Terminal oracle',(x,y),xytext=(-3,7),textcoords='offset points',ha='right',va='bottom',fontsize=6.5,color=col)
 axi.axhline(0,ls=':',color='#8899a7',lw=.8);axi.set_title(title,loc='left');axi.set_xlabel('Mean state fidelity');axi.set_ylabel('Transient skill');axi.set_xlim(0.39 if key=='T2_rq3_trivial' else 0.46,1.025)

save('figure_transient_skill',f)
# Rank stability across documented grid (no added experiment): a small companion figure.
f,axes=plt.subplots(1,2,figsize=(9.7,3.4),constrained_layout=True)
settings=[('T1_spin_R1_ranking','T1-spin'),('T1_device_lagos_ranking','T1-device'),('T2a_ranking','T2a'),('T2b_ranking','T2b'),('T3_ranking','T3')]
for i,(key,lbl) in enumerate(settings):
 vals=res[key];xs=[q['w'] for q in vals];tau=[q['kendall_tau'] for q in vals];col=[blue,green,purple,orange,grey][i]
 axes[0].plot(xs,tau,label=lbl,marker=['o','s','^','D','v'][i],lw=1.25,ls=['-','--','-.',':','-'][i],c=col)
 axes[1].plot(xs,[q['top1_changed'] for q in vals],marker=['o','s','^','D','v'][i],lw=1.25,ls=['-','--','-.',':','-'][i],c=col,label=lbl)
axes[0].set_ylabel('Kendall rank agreement');axes[1].set_ylabel('Top-model change indicator')
for q in axes:q.set_xlabel('Consistency weight $w$');q.set_xticks([.5,1,2]);q.set_ylim(-.06,1.08);q.legend(ncol=2,frameon=False,fontsize=7.2)
axes[0].set_title('Ranking agreement',loc='left');axes[1].set_title('Selection changes',loc='left')
save('figure_weight_sensitivity',f)
# data export and hash manifest
for name,df in [('p2_eval',p2),('p3_eval',p3),('p3_equivariance',eq),('p4_control_units',ctrl)]:df.to_csv(fig/f'{name}.csv',index=False)
with open(fig/'p6_results_frozen.json','w') as f:json.dump(res,f,indent=2)
manifest=[]
for f in sorted(fig.iterdir()):
 if f.is_file():manifest.append({'file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'role':'source/figure from frozen results'})
with open(fig/'figure_manifest.json','w') as f:json.dump(manifest,f,indent=2)
print('FIGURES_READY',len(manifest))

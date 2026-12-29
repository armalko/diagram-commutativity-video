"""Original scientific figures drawn exclusively from archived counts and predictions."""
import argparse
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('.work/mpl').resolve()))
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ink='#172E42'
ink2='#40586E'
blue='#3564B0'
green='#007E72'
pale='#D2EBE6'
gold='#A46514'
rust='#B3472B'
gray='#768696'
light='#E1E7EB'
faint='#F3F6F7'
purple='#80599B'
colors={'ce':ink,'mc':blue,'dfs':green,'all':gold,'local2':purple,'height':rust}
styles={'ce':('o','-'),'dfs':('s','-'),'mc':('^','--')}
labels={'ce':'Supervised','mc':'Random pairs','dfs':'DFS','height':'Height tree',
        'forest':'One forest','local2':'Short paths','triangle':'Triangles','root':'First root'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.0,'text.color':ink,
 'axes.labelcolor':ink2,'axes.labelsize':10,'axes.titlecolor':ink,'axes.titleweight':'bold',
 'axes.titlesize':11,'axes.titlepad':11,'axes.spines.right':False,'axes.spines.left':False,
 'axes.spines.top':False,'axes.spines.bottom':False,'axes.facecolor':'white',
 'xtick.color':ink2,'ytick.color':ink2,'xtick.major.size':0,'ytick.major.size':0,
 'xtick.major.pad':6,'ytick.major.pad':5,'axes.axisbelow':True,'lines.linewidth':2,
 'legend.frameon':False,'legend.fontsize':9.3,'legend.handlelength':1.8,
 'svg.fonttype':'none','axes.unicode_minus':True,'mathtext.fontset':'dejavusans'})
W=7.65

def finish(fig,out,key):
    for ext in ('png','svg'):
        fig.savefig(out/(key+'.'+ext),dpi=260,facecolor='white',
                    bbox_inches='tight',pad_inches=.10)
    plt.close(fig)

def clean(ax,axis='y'):
    ax.grid(True,axis=axis,color=light,lw=.75)
    ax.tick_params(labelsize=9.4)

def line(ax,x,y,m,label=None):
    marker,ls=styles[m]
    return ax.plot(x,y,ls,marker=marker,markersize=5,lw=1.8,color=colors[m],
                   label=label or labels[m],markeredgewidth=0)

def pairplot(t,out):
    data=t('paired')
    d=t('contrasts').query("study=='ten' and group=='overall'")
    fig,ax=plt.subplots(figsize=(W,2.20))
    plot=[('dfs','mc','DFS  vs  random'),('dfs','ce','DFS  vs  supervised'),('mc','ce','Random  vs  supervised')]
    clean(ax,'x')
    ax.axvline(0,lw=1.1,c=ink,zorder=1)
    for i,(a,b,txt) in enumerate(plot):
        r=d[(d.a==a)&(d.b==b)].iloc[0]
        delta=(data[a]-data[b]).values*100
        y=2-i
        ax.scatter(delta,np.full(len(delta),y+.17),s=17,color='#9FB0BD',zorder=3)
        ax.plot([r.cross_lo,r.cross_hi],[y-.08]*2,lw=2.5,color=colors[a],solid_capstyle='round')
        ax.scatter([r.delta_pp],[y-.08],marker='D',s=46,edgecolors='white',lw=.7,color=colors[a],zorder=3)
        ax.text(.224,y+.03,f'{r.delta_pp:+.3f}',va='center',ha='right',color=colors[a],weight='bold')
    ax.set_yticks([2,1,0],labels=[r[2] for r in plot])
    ax.set_xticks([-.15,-.10,-.05,0,.05,.1,.15])
    ax.set_xlim(-.183,.231);ax.set_ylim(-.4,2.49)
    ax.set_xlabel('Paired change in synthetic link F1 (percentage points)',labelpad=10)
    ax.legend(handles=[Line2D([],[],marker='o',ls='',color='#9FB0BD',label='One training seed'),
             Line2D([],[],marker='D',ls='-',color=green,label='Mean and 95% bootstrap interval')],
             loc='lower left',bbox_to_anchor=(-.02,1.01),ncol=2,borderaxespad=0)
    finish(fig,out,'01-paired-training')

def protocols(t,out):
    d=t('votes_scenes',dtype={'scene':str})
    panels=[('real','MOT17   ·   held-out scenes'),('mot20','MOT20   ·   transfer')]
    fig,axes=plt.subplots(1,2,figsize=(W,2.93),gridspec_kw={'wspace':.27})
    for ax,(key,title) in zip(axes,panels):
        x=d[d.study==key].pivot(index='scene',columns='method',values='overall_f1')
        delta=(x.dfs-x.ce)*100
        y=np.arange(len(x))
        clean(ax,'x')
        ax.hlines(y,0,delta,color=pale,lw=6)
        ax.scatter(delta,y,color=green,s=38,zorder=4,edgecolors='white',lw=.7)
        for yy,val in zip(y,delta):
            ax.text(val+.065,yy,f'{val:+.2f}',va='center',ha='left',size=9.5,color=ink,weight='bold')
        ax.set_yticks(y,labels=x.index)
        ax.set_ylim(len(x)-.45,-.55)
        ax.set_title(title,loc='left')
        ax.set_xticks([0,.5,1.,1.5,2.]);ax.set_xlim(0,2.13)
        ax.set_xlabel('Change in link F1 (pp)',labelpad=7)
        ax.set_ylabel('Scene',labelpad=6)
    finish(fig,out,'02-video-transfer')

def identity(t,out):
    df=t('votes_summary')
    ids=t('track_summary')
    fig,axes=plt.subplots(1,2,figsize=(W,2.65),gridspec_kw={'wspace':.28})
    for ax,name,dataset in zip(axes,['real','mot20'],['mot17','mot20']):
        tr=df[df.study==name].set_index('method')
        levels=ids[ids.dataset==dataset].pivot(index='level',columns='method',values='score')
        vals=[(tr.loc['dfs',k]-tr.loc['ce',k])*100 for k in ['short','long','overall']]
        vals+=[(levels.loc[z,'dfs']-levels.loc[z,'ce'])*100 for z in ['clip','video']]
        clean(ax,'x')
        ax.axvline(0,color=ink,lw=.9)
        for j,v in enumerate(vals):
            y=4-j if j<3 else 3.7-j
            col=green if v>0 else rust
            ax.barh(y,v,height=.48,color=col)
            ax.text(v+(.09 if v>0 else -.09),y,f'{v:+.2f}',va='center',
                    ha='left' if v>0 else 'right',color=col,size=9,weight='bold')
        ax.set_yticks([4,3,2,.7,-.3],labels=['Gap 2','Gap 5','All links','Clip ID','Video ID'])
        ax.axhline(1.33,c=light,lw=1)
        ax.set_title(dataset.upper(),loc='left')
        ax.set_xlim(-1.54,4.48);ax.set_xticks([-1,0,1,2,3,4])
        ax.set_xlabel('Change with DFS votes (pp)',labelpad=7)
        ax.set_ylim(-.8,4.5)
    finish(fig,out,'03-identity')

def timing(t,out):
    d=t('lag_timing')
    labels={'cpu':'CPU  ·  4 threads','mps':'Apple GPU  ·  MPS','cuda':'GPU  ·  CUDA'}
    devices=[dev for dev in labels if dev in set(d.device)]
    fig,axes=plt.subplots(1,len(devices),figsize=(W,2.67),gridspec_kw={'wspace':.25},squeeze=False)
    axes=axes[0]
    for ax,dev in zip(axes,devices):
        name=labels[dev]
        for m,c,mark,label in [('dfs',ink,'o','Cached DFS'),('parallel',green,'s','Parallel scan')]:
            rows=d[(d.device==dev)&(d.method==m)].sort_values('frames')
            x=np.log2(rows.frames.to_numpy());y=rows['median'].values
            ax.plot(x,y,c=c,marker=mark,ms=4.7,label=label)
            ax.fill_between(x,rows.low,rows.high,color=c,alpha=.13,lw=0)
            ax.text(x[-1]+.10,y[-1],f'{y[-1]:.1f}',c=c,va='center',weight='bold',size=9)
        ax.set_xlim(3.92,7.68)
        ax.set_xticks(x,labels=rows.frames)
        ax.set_yscale('log',base=2)
        view=d[(d.device==dev)&(d.method.isin(['dfs','parallel']))]
        lo,hi=min(.59,.74*view.low.min()),max(160,1.25*view.high.max())
        ticks=[2.**h for h in range(int(np.ceil(np.log2(lo))),int(np.log2(hi))+1)]
        ax.set_ylim(lo,hi)
        ax.set_yticks(ticks,labels=[f'{v:g}' for v in ticks])
        ax.set_xlabel('Frames per clip (log scale)',labelpad=8)
        ax.set_title(name,loc='left')
        clean(ax)
        ax.tick_params(labelsize=8.6)
    axes[0].set_ylabel('Loss and gradient (ms, log scale)',labelpad=6)
    axes[0].legend(loc='upper left',borderaxespad=.05)
    finish(fig,out,'04-lag-scaling')

def diagnostics(t,out):
    d=t('by_study')
    fig,axes=plt.subplots(1,2,figsize=(W,2.74),gridspec_kw={'wspace':.31})
    for ax,(v,mult,title) in zip(axes,[('f1_overall',100,'Link F1 (%)'),('probe',1,'Squared path residual')]):
        for m in ['ce','mc','dfs']:
            z=d[d.method==m].set_index('study')
            y=z.loc[['label01','label05','main','label50','label100'],v].to_numpy()*mult
            line(ax,[1,5,10,50,100],y,m)
        ax.set_title(title,loc='left')
        ax.set_xscale('log')
        ax.set_xticks([1,5,10,50,100],labels=['1','5','10','50','100'])
        ax.set_xlabel('Labelled frame pairs (%, log scale)',labelpad=7)
        ax.minorticks_off()
        clean(ax)
    axes[0].set_ylim(86.38,87.18);axes[1].set_ylim(.054,.144)
    axes[0].legend(loc='lower right',fontsize=8.5)
    finish(fig,out,'05-labels')

def curves(t,out):
    d=t('curves')
    fig,axes=plt.subplots(1,2,figsize=(W,2.62),gridspec_kw={'wspace':.25})
    for ax,key,title in zip(axes,['step','inc_setup'],['Equal updates','Elapsed training time']):
        for m in ['ce','mc','dfs']:
            a=d[d.method==m].groupby('step',as_index=False).mean(numeric_only=True)
            line(ax,a[key],a.val_f1_040*100,m)
        ax.set_title(title,loc='left')
        ax.set_xlabel('Optimizer updates' if key=='step' else 'Seconds, including setup',labelpad=8)
        clean(ax)
    axes[0].set_ylabel('Validation F1 (%) at fixed cost 0.40',labelpad=9)
    axes[0].legend(loc='lower right',fontsize=8.8)
    finish(fig,out,'06-learning-curves')

def certificates(t,out):
    d=t('certificate_audit')
    z=d.query("net=='dfs' and mix==1 and unit=='rows' and tolerance==.1").set_index('tree')
    fig,ax=plt.subplots(figsize=(W,1.91))
    names=['dfs','height','height_envelope']
    y=[2,1,0]
    start=np.zeros(3)
    for key,c,label in [('safe',green,'Certified within 0.10'),('breach',ink,'Observed violation'),
                        ('unresolved','#D7DDE2','Unresolved')]:
        ratio=(z.loc[names,key]/z.loc[names,'rows']*100).values
        ax.barh(y,ratio,left=start,height=.57,color=c,label=label)
        for xx,value,yy in zip(start,ratio,y):
            ax.text(xx+.5*value,yy,f'{value:.1f}%',va='center',ha='center',
                    color=ink if key=='unresolved' else 'white',weight='bold',fontsize=8.6)
        start+=ratio
    ax.set_yticks(y,labels=['DFS','Height tree','Height + envelope'])
    ax.set_xlim(0,100);ax.set_xticks([])
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.02),ncol=3,borderaxespad=0,
              columnspacing=1.1,fontsize=8.8,handlelength=1.1,handleheight=.78)
    finish(fig,out,'07-certificates')

def counts_grid(root,out):
    c=pd.read_csv(root/'costs.csv')
    b=json.loads((root/'minimum.json').read_text())['temporal']
    d=pd.DataFrame(b)
    s=pd.read_csv(root/'shortcuts.csv')
    fig,axes=plt.subplots(1,2,figsize=(W,2.81),gridspec_kw={'wspace':.32})
    ax=axes[0]
    for k,col,label in [('all_pairs',ink,'Enumerated pairs'),('dfs',green,'DFS checks'),
                        ('minimum',blue,'Minimum equations')]:
        ax.plot(d.frames,d[k].astype(float),c=col,label=label,marker='o',ms=3.8)
    ax.set_yscale('log')
    ax.set_yticks([1e1,1e5,1e9,1e13,1e17])
    ax.set_ylim(1,1e20);ax.set_xticks([8,16,24,32,48,64])
    ax.set_title('How many comparisons?',loc='left')
    ax.set_xlabel('Frames per clip',labelpad=7)
    clean(ax)
    ax.legend(loc='upper left',fontsize=8.3)
    ax=axes[1]
    x=s.frames
    ax.plot(x,np.ones(len(x))*100,color=green,label='DFS',lw=2)
    ax.plot(x,s.mc_hit_500*100,color=blue,label='500 random sets',lw=1.9,ls='--')
    ax.plot(x,s.mc_recall*100,color=rust,label='1 random set',marker='o',ms=3.7)
    ax.set_title('One corrupted shortcut',loc='left')
    ax.set_xlabel('Frames per clip',labelpad=7)
    ax.set_ylabel('Detection probability (%)')
    ax.set_ylim(-2,105);ax.set_xticks([8,12,16,20,24,28,32])
    clean(ax)
    ax.legend(loc='center left',fontsize=8.2,bbox_to_anchor=(.19,.56))
    finish(fig,out,'08-coverage')

def example(data,out):
    ex=data['repair']
    fig,axes=plt.subplots(1,2,figsize=(W,2.45),gridspec_kw={'wspace':.18})
    for ax,idx,title in zip(axes,[0,5],['GNN alone   ·   two errors','DFS votes   ·   both recovered']):
        r=ex['answers'][idx]
        coords=np.array(ex['tracks'])[:,:,1]
        times=np.arange(ex['source'],ex['target']+1)
        for j,c in enumerate([blue,green]):
            vals=coords[j]
            ax.plot(times,vals,lw=1.5,c=c,alpha=.72,zorder=1)
            ax.scatter(times,vals,marker=['o','s'][j],s=[30,29][j],edgecolors='white',lw=.85,c=c,zorder=3)
            dest=0 if r['to'][j]=='A' else 1
            ax.plot([times[0],times[-1]],[vals[0],coords[dest,-1]],c=rust if dest!=j else ink,
                    lw=1.6,zorder=2,dashes=(3,2))
            ax.text(times[0]-.23,vals[0],'AB'[j],ha='right',va='center',color=c,weight='bold')
            ax.text(times[-1]+.23,vals[-1],'AB'[j],ha='left',va='center',color=c,weight='bold')
        ax.set_title(title,loc='left',fontsize=10.7)
        ax.set_xlim(times[0]-.55,times[-1]+.55)
        ax.set_xticks(times);ax.set_ylim(.43,.96);ax.set_yticks([.5,.6,.7,.8,.9])
        ax.set_xlabel('Frame index',labelpad=6)
        clean(ax)
    axes[0].set_ylabel('Observed vertical position',labelpad=6)
    axes[1].set_yticklabels([])
    finish(fig,out,'09-crossing')

def gains(t,out):
    d=t('inference_summary')
    z=d.pivot(index='method',columns='dataset',values='pooled')
    a=t('basis_votes').pivot(index='method',columns='dataset',values='micro')
    fig,axes=plt.subplots(1,2,figsize=(W,2.83),gridspec_kw={'wspace':.18})
    methods=['forest','triangle','local2','mc0','dfs','split']
    for ax,col,title in zip(axes,['mot17','mot20'],['MOT17  ·  7 scenes','MOT20  ·  4 scenes']):
        for j,m in enumerate(methods):
            val=((z.loc[m,col] if m!='split' else a.loc[m,col])-z.loc['ce',col])*100
            c=green if m=='dfs' else blue if m=='split' else '#879CAF'
            ax.barh(5-j,val,color=c,height=.54)
            ax.text(val+.035,5-j,f'{val:+.2f}',va='center',ha='left',color=c if m in ['dfs','split'] else ink,
                    fontweight='bold',fontsize=9.5)
        ax.set_title(title,loc='left')
        ax.set_xlim(0,1.58)
        ax.set_xticks([0,.5,1.,1.5])
        ax.set_xlabel('Change in link F1 (pp)',labelpad=7)
        clean(ax,'x')
        ax.set_yticks(range(5,-1,-1),labels=['One forest','Triangles','Short paths','Random pairs','DFS','Split only'] if col=='mot17' else ['']*6)
    finish(fig,out,'10-fixed-votes')

def prefix_effect(t,out):
    d=t('visibility_scenes',dtype={'scene':str})
    series=d.pivot(index=['dataset','scene'],columns='group',values='split_minus_two_pp')
    fig,ax=plt.subplots(figsize=(W,2.60))
    x=np.arange(len(series))
    ax.axvspan(6.5,10.6,color=faint)
    ax.bar(x-.18,series['all'],.34,color=green,label='All source rows')
    ax.bar(x+.18,series['no_root'],.34,color=blue,label='Rows unreachable from either start')
    ax.axhline(0,color=gray,lw=.8)
    ax.set_yticks([0,1,2,3])
    ax.set_ylim(0,3.12)
    ax.set_xlim(-.6,10.6)
    ax.set_xticks(x,labels=[v[1] for v in series.index])
    ax.set_ylabel('Change in link F1 (pp)')
    ax.text(3,-.70,'MOT17',ha='center',fontsize=10.2,fontweight='bold',clip_on=False)
    ax.text(8.5,-.70,'MOT20',ha='center',fontsize=10.2,fontweight='bold',clip_on=False)
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.017,1.0),borderaxespad=0.)
    clean(ax)
    finish(fig,out,'11-prefix-effect')

def holdout_effect(root,out):
    hold=root/'holdout'
    details=pd.read_csv(hold/'scenes.csv',dtype={'scene':str})
    summary=json.loads((hold/'primary.json').read_text())
    counts=pd.read_csv(hold/'changes.csv').set_index('scene')
    data=details.query("dataset=='mot15' and group=='all'").copy().sort_values('delta_pp')
    fig,ax=plt.subplots(figsize=(W,2.76))
    ax.set_xlim(-1.64,1.60)
    ax.set_ylim(-.6,7.7)
    clean(ax,'x')
    ax.axvline(0,color=ink2,lw=.95,zorder=1)
    ax.axhspan(6.55,7.54,color=faint,zorder=0)
    ax.set_xticks(np.arange(-1.5,1.6,.5))
    labels=[]
    for i,row in enumerate(data.itertuples()):
        x=row.delta_pp
        c=green if x>0 else rust
        ax.barh(i,x,height=.50,color=c,zorder=3)
        side=1 if x>0 else -1
        ax.text(x+.055*side,i,f'{x:+.3f}'.replace('-','−'),ha='left' if x>0 else 'right',
                va='center',fontsize=9.6,color=c,fontweight='bold')
        labels.append(row.scene+'   '+format(counts.at[row.scene,'true_per_seed'],','))
    x=summary['delta_pp']
    a,b=summary['crossed_95_pp']
    ax.errorbar(x,7,xerr=[[x-a],[b-x]],fmt='D',mfc=ink,mec=ink,ms=6,
                ecolor=ink,capsize=4,lw=1.55,zorder=4)
    ax.text(b+.058,7,f'{x:+.3f}',ha='left',va='center',fontweight='bold',fontsize=9.6)
    labels.append('Pooled   '+format(counts.true_per_seed.sum(),','))
    ax.set_yticks(range(8),labels)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_xlabel('Change in link F1 from starting at the split (percentage points)',labelpad=8)
    finish(fig,out,'12-mot15-holdout')


def main(root,out,examples):
    out.mkdir(parents=True,exist_ok=True)
    def read(name,**kwargs):
        return pd.read_csv(root/'tables'/(name+'.csv'),**kwargs)
    for method in [pairplot,protocols,identity,timing,diagnostics,curves,certificates,gains,prefix_effect]:
        method(read,out)
    counts_grid(root,out)
    holdout_effect(root,out)
    if examples.exists():
        example(json.loads(examples.read_text()),out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--out',type=Path,default=Path('artifacts/figures'))
    p.add_argument('--examples',type=Path,default=Path('artifacts/examples.json'))
    args=p.parse_args()
    main(args.root,args.out,args.examples)

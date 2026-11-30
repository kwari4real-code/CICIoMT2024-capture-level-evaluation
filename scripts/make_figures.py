"""Redraws the manuscript figures that are not produced directly by the notebook (Figs. 1-4, 6, 7 and 10)
from the result tables in ../results/tables. Figs. 5, 8, 9, 11 and 12 are produced by Cell 7 of the notebook."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import os
HERE=os.path.dirname(os.path.abspath(__file__))
T=os.path.join(HERE,'..','results','tables')+os.sep; O=os.path.join(HERE,'..','figures')+os.sep
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':7.5,'axes.labelsize':7,'legend.fontsize':6.5,
 'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.spines.top':False,'axes.spines.right':False})
MCOL={'CatBoost':'#2a78d6','CatBoostLag':'#7fb0ec','MLP':'#eb6834','FTTransformer':'#1baf7a','LinearSVM':'#8a8984','TCN':'#4a3aa7','CNNBiLSTM':'#b0451a','Rule':'#c4c3bd'}
ORDER=['CatBoost','CatBoostLag','MLP','FTTransformer','LinearSVM','TCN','CNNBiLSTM','Rule']
def save(f,n): f.savefig(O+n+'.png',dpi=600,bbox_inches='tight'); f.savefig(O+n+'.pdf',bbox_inches='tight'); plt.close(f)

# ---- Fig 1: split schematic
f,ax=plt.subplots(figsize=(7.0,3.1)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,52)
C={'train':'#2a78d6','val':'#7fb0ec','test':'#eb6834','drop':'#e5e4e0','off':'#ffffff'}
rows=[('S1','Random stratified rows of the pooled official training and test captures (70/30; 15% of training for validation)'),
('S2, S2N','As S1 after removing duplicate rows (single-precision duplicates; near duplicates at two decimals)'),
('S3','Official partition: 51 training captures, 21 held-out test captures; capture-disjoint validation'),
('S4R','Training pool only: 5 folds of random rows (out-of-fold predictions for every pool row)'),
('S4G','Training pool only: 5 folds of whole captures (or contiguous segments); same rows as S4R'),
('S5','Every capture: first 59.5% training, next 10.5% validation, last 30% test')]
rng=np.random.RandomState(3)
for i,(name,desc) in enumerate(rows):
    y=45-i*8; ax.text(0,y+2.2,name,fontsize=7,weight='bold',va='center')
    import textwrap; ax.text(0,y-2.2,textwrap.fill(desc,68),fontsize=5.8,va='center',color='#444',linespacing=1.1)
    # four captures as bars from x=62..100
    for c in range(4):
        x0=60+c*10; w=9; ax.add_patch(Rectangle((x0,y-2.5),w,5,fc='#f4f3ef',ec='#9a9993',lw=0.4))
        n=24; seg=w/n
        for k in range(n):
            if name=='S1' or name=='S2, S2N':
                r=rng.rand(); col=C['test'] if r<.3 else (C['val'] if r<.3+.105 else C['train'])
                if name=='S2, S2N' and rng.rand()<.15: col=C['drop']
            elif name=='S3': col=C['test'] if c==3 else (C['val'] if c==2 else C['train'])
            elif name=='S4R':
                if c==3: col=C['off']
                else: col=C['test'] if rng.rand()<.2 else C['train']
            elif name=='S4G':
                col=C['off'] if c==3 else (C['test'] if c==0 else C['train'])
            else:
                p=k/n; col=C['train'] if p<.595 else (C['val'] if p<.7 else C['test'])
            ax.add_patch(Rectangle((x0+k*seg,y-2.5),seg,5,fc=col,ec='none'))
        if name in ('S4R','S4G') and c==3: ax.text(x0+w/2,y,'official\ntest capture\n(not used)',fontsize=4.5,ha='center',va='center',color='#777')
for j,(lab,col) in enumerate([('Training',C['train']),('Validation',C['val']),('Test',C['test']),('Removed',C['drop'])]):
    xx=[60,71,84,92][j]; ax.add_patch(Rectangle((xx,-1.2),2.2,2.2,fc=col,ec='#9a9993',lw=0.3)); ax.text(xx+3,0,lab,fontsize=5.8,va='center')
ax.text(60,50.5,'Four illustrative captures (rows in capture order)',fontsize=6,color='#444')
save(f,'Fig02_split_strategies')

# ---- Fig 2: detector block diagrams
f,ax=plt.subplots(figsize=(7.0,3.4)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,60)
def box(x,y,w,h,t,fc='#eef4fc'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=0.8',fc=fc,ec='#5f5e5a',lw=0.5)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=5.4)
def arrow(x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',lw=0.5,color='#5f5e5a'))
rowsd=[('Rule (OneR)',['44 features','10 quantile bins\nper feature','Bin -> class\n(class-weighted)','Best feature\n(validation)','Class']),
('LinearSVM',['44 features','Signed log +\nstandardise','Linear SVM\none-vs-rest, C','Softmax of\ndecision values','6 classes']),
('CatBoost',['44 features','Signed log +\nstandardise','Gradient-boosted\noblivious trees','Early stopping\n(100 rounds)','6 classes']),
('CatBoostLag',['Row t and rows\nt-7..t-1','Row t, mean and\nSD of t-7..t-1','Gradient-boosted\noblivious trees','Early stopping\n(100 rounds)','6 classes']),
('MLP',['44 features','[Linear-BN-ReLU-\nDropout] x layers','Linear','Softmax','6 classes']),
('FT-Transformer',['44 features','Feature tokens\n+ [CLS]','Transformer\nencoder x layers','LayerNorm-ReLU-\nLinear on [CLS]','6 classes']),
('TCN',['Window 8 x 44','Causal dilated\nConv1d blocks','Last time step','Linear','6 classes']),
('CNN-BiLSTM',['Window 8 x 44','Conv1d(k=3)-\nBN-ReLU','BiLSTM','Linear on last\ntime step','6 classes'])]
for i,(n,st) in enumerate(rowsd):
    y=53-i*7.3; ax.text(0,y+2,n,fontsize=6.5,weight='bold',va='center')
    xs=[16,33,50,67,84]
    for j,(x,t) in enumerate(zip(xs,st)):
        box(x,y,13,4.2,t,fc='#fbe9df' if j==4 else '#eef4fc')
        if j: arrow(xs[j-1]+13.4,y+2.1,x-0.4,y+2.1)
save(f,'Fig03_detectors')

# ---- Fig 4: gaps (shared axis)
G=pd.read_csv(T+'T2_gaps_cluster_bootstrap.csv'); G=G[(G.metric=='macro_f1')&(G.level=='cap5k')]
f,axs=plt.subplots(1,2,figsize=(7.0,2.6),sharex=True,sharey=True)
for ax,(cmp,title) in zip(axs,[('S1-S3','(a) S1 − S3 (official held-out captures)'),('S4R-S4G','(b) S4R − S4G (training pool)')]):
    d=G[G.comparison==cmp].set_index('model').reindex(ORDER[::-1])
    yy=np.arange(len(d)); ax.axvline(0,color='#333',lw=0.6)
    for k,(m,r) in enumerate(d.iterrows()):
        ax.plot([r.ci_low,r.ci_high],[k,k],color=MCOL[m],lw=1.2); ax.plot(r.gap,k,'o',color=MCOL[m],ms=3.5)
    ax.set_yticks(yy); ax.set_yticklabels(d.index); ax.set_title(title,loc='left'); ax.set_xlabel('Macro-F1 gap (95% capture-level interval)')
save(f,'Fig06_gaps')

# ---- Fig 5: per capture S4R vs S4G
P=pd.read_csv(T+'T4_per_group_S4R_vs_S4G.csv'); P=P[P.cap==True]
f,axs=plt.subplots(1,3,figsize=(7.0,2.5),sharey=True)
for ax,m in zip(axs,['CatBoost','MLP','TCN']):
    d=P[P.model==m]
    for _,r in d.iterrows():
        col='#2a78d6' if r.cls=='DDoS' else '#eb6834'; ax.plot([0,1],[r.recall_S4R,r.recall_S4G],color=col,lw=0.6,alpha=0.75,marker='o',ms=1.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Random rows\n(S4R)','Held-out capture\n(S4G)']); ax.set_xlim(-0.25,1.25); ax.set_title(m)
axs[0].set_ylabel('Recall of the capture (mean over seeds)')
from matplotlib.lines import Line2D
axs[2].legend([Line2D([0],[0],color='#2a78d6'),Line2D([0],[0],color='#eb6834')],['DDoS capture','DoS capture'],frameon=False,loc='lower left')
save(f,'Fig07_per_capture_S4R_S4G')

# ---- Fig 7: window ablation
W=pd.read_csv(T+'T10_ablations.csv'); W=W[W.model=='TCN']
lab={'main':'L = 8, capture context (main)','win_partition':'L = 8, partition context','win_segment':'L = 8, no cross-partition context','win_shuffled':'L = 8, order shuffled','win_L3':'L = 3','win_L1':'L = 1 (no context)'}
col={'main':'#4a3aa7','win_partition':'#7fb0ec','win_segment':'#1baf7a','win_shuffled':'#eb6834','win_L3':'#8a8984','win_L1':'#3d3d3a'}
f,ax=plt.subplots(figsize=(7.0,2.5)); sp=['S1','S3','S4G']; n=len(lab); w=0.8/n
for i,(t,l) in enumerate(lab.items()):
    r=W[W.tag==t].iloc[0]; v=[float(str(r[s]).split(' ')[0]) for s in sp]; e=[float(str(r[s]).split('± ')[1]) if '±' in str(r[s]) else 0 for s in sp]
    ax.bar(np.arange(3)+(i-n/2+.5)*w,v,w*0.92,yerr=e,color=col[t],label=l,error_kw=dict(lw=0.5,capsize=1))
ax.set_xticks(range(3)); ax.set_xticklabels(['S1 (random rows)','S3 (official held-out captures)','S4G (held-out captures, training pool)'])
ax.set_ylim(0.6,1.0); ax.set_ylabel('TCN macro-F1 (mean ± SD over seeds)'); ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(0.5,-0.18))
save(f,'Fig10_window_ablation')

# ---- Fig 8: IAT by capture
B=pd.read_csv(T+'B8_per_capture_medians_IAT_Rate_Weight.csv')
cc={'Benign':'#3d3d3a','DDoS':'#2a78d6','DoS':'#7fb0ec','MQTT':'#1baf7a','Recon':'#eb6834','Spoofing':'#b0451a'}
B=B.sort_values(['label6','_part','_file']).reset_index(drop=True)
f,axs=plt.subplots(1,2,figsize=(7.0,2.6),gridspec_kw=dict(width_ratios=[1,1.3]))
for i,r in B.iterrows():
    mk='o' if r._part=='train' else '^'
    axs[0].plot(i,max(r.IAT,1e-2),mk,color=cc[r.label6],ms=3)
    if 8.45e7<r.IAT<8.49e7: axs[1].plot(i,r.IAT/1e7,mk,color=cc[r.label6],ms=3)
axs[0].set_yscale('log'); axs[0].set_ylabel('Median IAT of the capture'); axs[0].set_xlabel('Capture file (grouped by class)'); axs[0].set_xticks([])
axs[0].set_title('(a) All 72 captures (log scale)',loc='left')
axs[1].set_ylabel('Median IAT (x 10$^7$)'); axs[1].set_xlabel('Capture file (grouped by class)'); axs[1].set_xticks([])
axs[1].set_title('(b) Captures with median IAT near 8.47 x 10$^7$',loc='left'); axs[1].ticklabel_format(axis='y',useOffset=False)
h=[Line2D([0],[0],marker='o',ls='',color=c,ms=3,label=k) for k,c in cc.items()]+[Line2D([0],[0],marker='o',ls='',color='#777',ms=3,label='Training capture'),Line2D([0],[0],marker='^',ls='',color='#777',ms=3,label='Test capture')]
f.legend(handles=h,frameon=False,ncol=8,loc='lower center',bbox_to_anchor=(0.5,-0.08))
save(f,'Fig04_IAT_by_capture')

# ---- Fig. 1: evaluation framework

f,ax=plt.subplots(figsize=(7.2,4.6)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,64)
C={'data':'#e8f1fc','split':'#fdeee6','model':'#e6f5ef','eval':'#f1effa'}
def box(x,y,w,h,title,body,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=C[c],ec='#5f5e5a',lw=0.6))
    ax.text(x+w/2,y+h-2.1,title,ha='center',va='center',fontsize=7,weight='bold')
    ax.text(x+w/2,y+(h-3.6)/2,body,ha='center',va='center',fontsize=5.6,linespacing=1.25)
def arr(x1,y1,x2,y2):
    ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.8,color='#3d3d3a',mutation_scale=7))
W,H=29,16.5
# row 1
box(1,45,W,H,'1  Data','CICIoMT2024 Wi-Fi/MQTT feature files\n72 captures (51 training, 21 test)\n8,775,013 rows, 44 features\n6 classes, 19 attack types','data')
box(35.5,45,W,H,'2  Data levels','Systematic sampling per capture\n5,000 rows (334,589; main)\n20,000 rows (1,242,292)\nFull files (8,775,013)','data')
box(70,45,W,H,'3  Audit','Duplicates: exact, single precision,\nnear (1–3 decimals), without IAT\nLabel-conflicting groups\nPer-capture feature medians','data')
# row 2
box(70,24.5,W,H,'4  Split strategies','S1 random rows; S2/S2N deduplicated\nS3 official held-out captures (+S3tail)\nS4R vs S4G grouped control in pool\nS5 within-capture time','split')
box(35.5,24.5,W,H,'5  Inputs','Signed log + standardisation\n(training rows only)\nWindows of $L$ = 8 rows per capture\n(TCN, CNN–BiLSTM, CatBoostLag)','split')
box(1,24.5,W,H,'6  Detectors','Rule, Linear SVM, CatBoost,\nCatBoostLag, MLP, FT-Transformer,\nTCN, CNN–BiLSTM; equal budget of\n10 trials, capture-disjoint validation','model')
# row 3
box(1,4,W,H,'7  Evaluation','Multi-class: macro-F1, MCC, accuracy\nBinary: ROC-AUC, recall at 1%/5% FPR\nMissed vs mislabelled attacks\nPer class, attack type and capture','eval')
box(35.5,4,W,H,'8  Statistics','Capture-level cluster bootstrap\n(5 seeds, 2,000 replicates)\nWilcoxon over captures, Holm\nRank probabilities; mix decomposition','eval')
box(70,4,W,H,'9  Probes and ablations','Grouped adversarial validation\nSingle features, permutation importance\nTiming-feature removal; windows\nImbalance; tuning; data volume','eval')
arr(30.6,53.2,35.1,53.2); arr(65.1,53.2,69.6,53.2); arr(84.5,44.6,84.5,41.4)
arr(69.6,32.7,65.1,32.7); arr(35.1,32.7,30.6,32.7); arr(15.5,24.1,15.5,20.9)
arr(30.6,12.2,35.1,12.2); arr(65.1,12.2,69.6,12.2)
save(f,'Fig01_framework')

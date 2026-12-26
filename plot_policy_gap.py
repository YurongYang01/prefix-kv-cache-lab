"""Figure 2 of the research note: adaptive gain against two baselines."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
data=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'trace-results.json').read_text())
names=["Consumer chat","Business API","Coding","Constructed mixed"]
caps=['1024','4096','16384']
gain=np.zeros((4,3));gap=gain.copy()
for i,(name,rows) in enumerate(data['cases'].items()):
    for j,c in enumerate(caps):
        x=rows[c];a=x['adaptive']['compute_saved_pct']
        gain[i,j]=a-x['lru']['compute_saved_pct']
        gap[i,j]=a-max(v['compute_saved_pct'] for k,v in x.items() if k!='adaptive')
fig,axs=plt.subplots(1,2,figsize=(12,5.3),constrained_layout=True)
fig.patch.set_facecolor('#101C2A')
for ax,m,title,lim in [(axs[0],gain,"Adaptive vs LRU",12),(axs[1],gap,"Adaptive vs best fixed",1.6)]:
    im=ax.imshow(m,cmap='RdYlGn',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            val=m[i,j];ax.text(j,i,f'{val:+.2f}',ha='center',va='center',fontsize=13,
                              fontweight='bold',color='white' if abs(val)>lim*.60 else '#152436')
    ax.set_xticks(range(3),['16k','64k','256k']);ax.set_yticks(range(4),names)
    ax.set_xlabel('Cache budget (16-token blocks expressed as tokens)',color='#B3C2D4',fontsize=9)
    ax.set_title(title,color='#F0F7FF',fontweight='bold',loc='left')
    ax.tick_params(colors='#B3C2D4',labelsize=10,length=0)
    for s in ax.spines.values():s.set_visible(False)
    cb=fig.colorbar(im,ax=ax,shrink=.75)
    cb.set_label('Percentage points',color='#B3C2D4',fontsize=9);cb.ax.tick_params(colors='#B3C2D4',labelsize=9)
fig.suptitle('A stronger baseline changes the conclusion',color='#F0F7FF',fontsize=19,fontweight='bold')
fig.savefig(sys.argv[2] if len(sys.argv)>2 else 'policy-gap.png',dpi=170)

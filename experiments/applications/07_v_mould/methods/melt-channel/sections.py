from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;names=sys.argv[1:]
fig,axes=plt.subplots(2,len(names),figsize=(6*len(names),7),squeeze=False,constrained_layout=True)
for col,name in enumerate(names):
 d=R/'runs'/name;rec=json.loads((d/'run.json').read_text());q=np.loadtxt(R/'inputs'/f'{rec["case"]}.particles.txt');frames=np.loadtxt(d/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
 size=(d/'simulation.bin').stat().st_size//(len(q)*38*8);state=np.memmap(d/'simulation.bin',dtype='<f8',mode='r',shape=(size,len(q),38))[-1];x,y,z=state[:,:3].T
 F=state[:,6:15].reshape(-1,3,3)@state[:,15:24].reshape(-1,3,3);h=state[:,34]**(1/3);ext=.5*np.sum(np.abs(F),axis=2)*h[:,None]
 frac=np.clip(state[:,36]/2000,0,1);color=np.column_stack([.28+.68*frac,.44+.10*frac,.81-.62*frac])
 ax=axes[0,col];mask=abs(x-.48)<.035
 ax.scatter(z[mask],y[mask],s=15,c=color[mask],zorder=4)
 for i in np.flatnonzero(mask):ax.add_patch(plt.Rectangle((z[i]-ext[i,2],y[i]-ext[i,1]),2*ext[i,2],2*ext[i,1],facecolor='none',edgecolor=color[i],linewidth=.35,alpha=.5))
 zz=np.linspace(.375,.625,101);yy=.3125+.75*np.abs(zz-.5);ax.fill_between(zz,.29,yy,color='#bbc2ca');ax.plot(zz,yy,color='#536170');ax.axhline(.40625,color='#536170',ls='--',label='Rim')
 # Geometric equal-volume level is a reference only, not a predicted simulator result.
 volume=q[:,3].sum();lo,hi=0.,.09375
 for _ in range(70):
  mid=(lo+hi)/2;v=(.40625*mid**2+2*mid**3/3)/.75
  if v<volume:lo=mid
  else:hi=mid
 ax.axhline(.3125+(lo+hi)/2,color='#2c8a59',ls=':',label='Equal-volume level reference')
 ax.set(xlabel='Across channel, z (m)',ylabel='Height, y (m)',xlim=(.36,.64),ylim=(.29,.47),title=f'{name.replace("-"," ")} | final transverse slice')
 ax.legend(fontsize=8);ax.grid(alpha=.2);ax.set_aspect('equal',adjustable='box')
 ax=axes[1,col];mask=abs(z-.5)<.024;ax.scatter(x[mask],y[mask],s=17,c=color[mask],zorder=4)
 xx=np.linspace(.25,.75,101);yy=np.maximum(.3125,.3125+xx-.65625);ax.fill_between(xx,.29,yy,color='#bbc2ca');ax.plot(xx,yy,color='#536170');ax.axhline(.40625,color='#536170',ls='--');ax.axhline(.3125+(lo+hi)/2,color='#2c8a59',ls=':')
 ax.set(xlabel='Along channel, x (m)',ylabel='Height, y (m)',xlim=(.24,.76),ylim=(.29,.47),title=f'Final longitudinal centre slice | t = {frames[-1,1]:.2f} s');ax.grid(alpha=.2);ax.set_aspect('equal',adjustable='box')
fig.suptitle('Saved final particles in the V-channel\nSlices show nearby particles; dotted line is a geometric reference',fontsize=11)
fig.savefig(R/'media'/('sections-'+'__'.join(names)+'.png'),dpi=180)

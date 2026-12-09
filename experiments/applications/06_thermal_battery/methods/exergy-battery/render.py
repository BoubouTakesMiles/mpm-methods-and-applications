from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
R=Path(__file__).resolve().parent;OUT=R/'media'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f7f9fc','axes.facecolor':'#ffffff','axes.labelcolor':'#25364a','text.color':'#15263a','xtick.color':'#40516a','ytick.color':'#40516a','grid.alpha':.17,'savefig.facecolor':'#f7f9fc'})
names=['moderate-refined','hotter-refined'];labels=['Moderate wall | 320 K','Hotter wall | 360 K'];colors=['#1779a5','#d35a27']
summary=json.loads((R/'derived'/'summary.json').read_text());cases=[]
phasecmap=LinearSegmentedColormap.from_list('phase',['#274b96','#4bc3c5','#ffca55'])
for name in names:
 d=R/'runs'/name;rec=json.loads((d/'run.json').read_text());q=np.loadtxt(rec['command'][1]);f=np.genfromtxt(d/'simulation.frames.csv',delimiter=',',names=True);a=np.genfromtxt(d/'simulation.steps.csv',delimiter=',',names=True)
 p=np.memmap(d/'simulation.bin',dtype='<f8',mode='r',shape=(len(f),len(q),8));e=p[:,:,5];t=300+np.minimum(e,0)/1000+np.maximum(e-20000,0)/1000;lf=np.clip(e/20000,0,1)
 s=1000*np.log(np.minimum(t,300)/290)+np.clip(e,0,20000)/300+1000*np.log(np.maximum(t,300)/300);b=e+10000-290*s
 z=np.unique(q[:,2]);mask=q[:,2]==z[len(z)//2];nx=len(np.unique(q[:,0]));ny=len(np.unique(q[:,1]));
 cases.append(dict(q=q,f=f,a=a,p=p,t=t,lf=lf,b=b,mask=mask,nx=nx,ny=ny,end=float(a['time'][-1])))
def field(case,key,index):return case[key][index,case['mask']].reshape(case['nx'],case['ny']).T
def decorate(ax):
 ax.set(xlim=(0,25),ylim=(-1.2,13),xlabel='Width (cm)',ylabel='Height (cm)');ax.set_aspect('equal')
 ax.add_patch(Rectangle((0,-.9),25,.9,facecolor='#df6c3e',edgecolor='none',zorder=5))
 ax.add_patch(Rectangle((0,0),25,12.5,fill=False,edgecolor='#45586e',linewidth=1.5,zorder=6))
 for x in [4,12.5,21]:ax.annotate('',xy=(x,.8),xytext=(x,-.7),arrowprops=dict(arrowstyle='->',color='#a83e17',lw=1.5),zorder=8)

# Exact saved-particle slices, and block fields at the same endpoints.
fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
for col,c in enumerate(cases):
 for row,(key,cmap,vmin,vmax,title) in enumerate([('t','inferno',290,365,'Temperature (K)'),('lf',phasecmap,0,1,'Liquid fraction'),('b','viridis',0,10000,'Thermal exergy (J/kg)')]):
  ax=axes[row,col];im=ax.imshow(field(c,key,-1),origin='lower',extent=(0,25,0,12.5),interpolation='nearest',cmap=cmap,vmin=vmin,vmax=vmax);decorate(ax)
  ax.set_title(f'{labels[col]}\n{title} | t = {c["end"]:.3f} s')
  if col==1:fig.colorbar(im,ax=axes[row,:],shrink=.8,pad=.02)
fig.suptitle('Thermal battery: equal stored energy, different final states\nBoth cases add 97.656 kJ; maps show the saved centre slice',fontsize=15)
fig.supxlabel('Fixed particle positions; conduction and melting only. Colours retain the numerical temperature overshoot.',fontsize=10)
fig.savefig(OUT/'endpoint-fields.png',dpi=160);plt.close(fig)

# Particle view: no reconstruction or material motion is invented.
fig=plt.figure(figsize=(12,5.7),layout='constrained')
for col,c in enumerate(cases):
 ax=fig.add_subplot(1,2,col+1,projection='3d');xyz=(c['q'][:,:3]-[.375,.25,.4375])*100
 ax.scatter(xyz[:,0],xyz[:,2],xyz[:,1],c=c['lf'][-1],cmap=phasecmap,vmin=0,vmax=1,s=5,depthshade=False,alpha=.83,edgecolors='none')
 plate=Poly3DCollection([[(0,0,-.3),(25,0,-.3),(25,12.5,-.3),(0,12.5,-.3)]],facecolor='#d96237',alpha=.75);ax.add_collection3d(plate)
 for xx in [0,25]:
  for zz in [0,12.5]:ax.plot([xx,xx],[zz,zz],[0,12.5],color='#5e718b',lw=.8)
 for yy in [0,12.5]:
  ax.plot([0,25,25,0,0],[0,0,12.5,12.5,0],[yy]*5,color='#5e718b',lw=.8)
 ax.set(xlim=(0,25),ylim=(0,12.5),zlim=(-.5,12.5),xlabel='Width (cm)',ylabel='Depth (cm)',zlabel='Height (cm)' if col==0 else '');ax.set_box_aspect((2,1,1));ax.view_init(elev=22,azim=-58)
 ax.set_title(f'{labels[col]}\n{c["end"]:.3f} s | {c["a"]["liquid_fraction"][-1]*100:.1f}% melted',pad=10)
 ax.xaxis.pane.fill=ax.yaxis.pane.fill=ax.zaxis.pane.fill=False
fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=phasecmap),ax=fig.axes,shrink=.66,label='Liquid fraction: 0 = solid, 1 = liquid',pad=.02)
fig.suptitle('Saved particles at the same 97.656 kJ charging target',fontsize=15)
fig.supxlabel('8,192 particles per case. Positions are fixed in this conduction-only model.',fontsize=10)
fig.savefig(OUT/'endpoint-particles.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
for c,label,color in zip(cases,labels,colors):
 a=c['a'];axes[0,0].plot(a['time'],a['energy_added_J']/1000,color=color,lw=2.5,label=label);axes[0,0].scatter(c['end'],a['energy_added_J'][-1]/1000,color=color,zorder=5)
 axes[0,1].plot(a['time'],a['liquid_fraction']*100,color=color,lw=2.5,label=label)
 axes[1,0].plot(a['energy_added_J']/1000,a['exergy_destroyed_J']/1000,color=color,lw=2.5,label=label)
axes[0,0].axhline(97.65625,color='#6c7784',ls='--',lw=1);axes[0,0].set(title='Charging time at equal stored energy',xlabel='Simulation time (s)',ylabel='Added thermal energy (kJ)');axes[0,0].legend(loc='lower right')
axes[0,1].set(title='Melting during charging',xlabel='Simulation time (s)',ylabel='Mass-weighted liquid fraction (%)',ylim=(0,65));axes[0,1].legend(loc='lower right')
axes[1,0].set(title='Computed exergy destruction',xlabel='Added thermal energy (kJ)',ylabel='Exergy destroyed (kJ)');axes[1,0].legend(loc='upper left')
stored=np.array([c['a']['exergy_stored_J'][-1] for c in cases])/1000;destroy=np.array([c['a']['exergy_destroyed_J'][-1] for c in cases])/1000
ax=axes[1,1];ax.bar([0,1],stored,color='#238b85',width=.55,label='Stored exergy');ax.bar([0,1],destroy,bottom=stored,color='#b5bfcd',width=.55,label='Destroyed (balance)')
for j,c in enumerate(cases):
 ax.text(j,stored[j]/2,f'{stored[j]:.2f}',ha='center',va='center',color='white',weight='bold');ax.text(j,stored[j]+destroy[j]/2,f'{destroy[j]:.2f}',ha='center',va='center',weight='bold')
 ax.text(j,stored[j]+destroy[j]+.45,f'{c["a"]["exergy_efficiency"][-1]*100:.1f}% retained',ha='center',weight='bold',fontsize=10)
ax.set(title='Where the supplied exergy goes',ylabel='Thermal exergy (kJ)',xticks=[0,1],xticklabels=['320 K wall','360 K wall'],ylim=(0,23));ax.legend(loc='upper left',fontsize=9)
for ax in axes.flat:ax.grid(axis='y');ax.set_axisbelow(True)
fig.suptitle('Hotter charging is faster, with lower exergy efficiency\nSame store and energy target; environment reference = 290 K',fontsize=15)
fig.supxlabel('Thermal calculation only. Reported destruction includes numerical effects; no electrical output is simulated.',fontsize=10)
fig.savefig(OUT/'comparison-plots.png',dpi=170);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
for col,c in enumerate(cases):
 ax=axes[col];a=c['a'];wall=[320,360][col];ax.plot(a['time'],a['T_max_K'],color=colors[col],label='Hottest particle');ax.plot(a['time'],a['T_mean_K'],color='#41546d',label='Mean particle temperature');ax.axhline(wall,color='#9a2537',ls='--',label=f'Heating wall: {wall} K');ax.set(title=labels[col],xlabel='Simulation time (s)',ylabel='Temperature (K)');ax.legend(fontsize=9);ax.grid()
fig.suptitle('Retained numerical limitation: particle temperature overshoot',fontsize=15)
fig.savefig(OUT/'temperature-check.png',dpi=160);plt.close(fig)

# Same-clock animation. Show only stored frames; freeze a case after its target.
fig,axes=plt.subplots(2,2,figsize=(10,6.7),layout='constrained');images=[];titles=[]
for row,key in enumerate(['t','lf']):
 for col,c in enumerate(cases):
  ax=axes[row,col];im=ax.imshow(field(c,key,0),origin='lower',extent=(0,25,0,12.5),interpolation='nearest',cmap='inferno' if key=='t' else phasecmap,vmin=290 if key=='t' else 0,vmax=365 if key=='t' else 1);decorate(ax);images.append((im,c,key));titles.append(ax)
 fig.colorbar(images[-1][0],ax=axes[row,:],shrink=.8,pad=.02,label='Temperature (K)' if key=='t' else 'Liquid fraction')
fig.suptitle('Charging a phase-change thermal battery\nSaved centre-slice fields; both cases stop at the same energy target',fontsize=14)
fig.supxlabel('Conduction only; particles stay in place. A case is held on its final image after charging stops.',fontsize=9)
frames=[]
for now in np.linspace(0,max(c['end'] for c in cases),58):
 for index,(im,c,key) in enumerate(images):
  j=max(0,min(len(c['f'])-1,np.searchsorted(c['f']['time'],now,side='right')-1));
  if now>=c['end']-1e-10:j=len(c['f'])-1
  im.set_data(field(c,key,j));label=labels[index%2];end=' | target reached' if j==len(c['f'])-1 else ''
  titles[index].set_title(f'{label} | t = {c["f"]["time"][j]:.3f} s{end}',fontsize=10)
 fig.canvas.draw();frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
frames[0].save(OUT/'charging-comparison.gif',save_all=True,append_images=frames[1:],duration=[120]*(len(frames)-1)+[1600],loop=0,optimize=False)
plt.close(fig)
for p in OUT.iterdir():print(p.name,p.stat().st_size)

from pathlib import Path
import json,itertools,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import expm
R=Path(__file__).resolve().parent;D=R/'derived';out=D/'figures';out.mkdir(exist_ok=True)
report=R.parent/'report-draft/figures';data=json.loads((D/'results.json').read_text())
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'savefig.dpi':180,'font.family':'DejaVu Sans'})
def save(fig,name,report_copy=False):
 fig.savefig(out/f'{name}.png',bbox_inches='tight',facecolor='white')
 if report_copy:fig.savefig(report/f'deformation-{name}.png',bbox_inches='tight',facecolor='white')
 plt.close(fig)
square=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[-1,-1,0]])*.0625
def motionrow(axes,c):
 a0=np.loadtxt(R/'runs'/f'{c["id"]}-0.csv',delimiter=',',skiprows=1);mask=a0[:,3]==np.unique(a0[:,3])[3]
 for ax,s in zip(axes,c['snapshots']):
  a=np.loadtxt(R/'runs'/f'{c["id"]}-{s["step"]}.csv',delimiter=',',skiprows=1)
  E=expm(np.array(c['L'])*s['time']);b=np.array(c['base']);q=.5+square@E.T+b*s['time']
  ax.plot(q[:,0],q[:,1],'--',color='#c6531a',lw=1.3,label='Exact continuum boundary')
  ax.scatter(a[mask,1],a[mask,2],s=10,color='#166b90',label='Saved particles (one layer)')
  ax.set(xlim=(.405,.615),ylim=(.395,.605),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f't = {s["time"]:g} s');ax.grid(alpha=.15)
 axes[0].text(-.40,.5,f'dt = {c["dt"]:g} s',rotation=90,transform=axes[0].transAxes,ha='center',va='center')
for field in ('translation','rotation','stretch','shear'):
 cases=[c for c in data['motion'] if c['field']==field]
 for c in cases:
  fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout='constrained');motionrow(axes,c);fig.suptitle(field.capitalize());save(fig,c['id'])
 fig,axes=plt.subplots(3,3,figsize=(9,9.6),layout='constrained')
 for row,c in zip(axes,cases):motionrow(row,c)
 fig.suptitle(field.capitalize()+' | prescribed face velocities; 512 particles')
 fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,fontsize=9)
 save(fig,field,True)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for field in ('rotation','stretch'):
 cases=[c for c in data['motion'] if c['field']==field];dt=np.array([c['dt'] for c in cases]);err=np.array([c['snapshots'][-1]['F_exact_relative_max'] for c in cases])
 axes[0].loglog(dt,err,'o-',label=field.capitalize())
axes[0].set(xlabel='Time step (s)',ylabel='Maximum relative F error',title='Error against exact motion at 0.2 s');axes[0].legend();axes[0].grid(alpha=.2,which='both')
for c in data['motion']:
 if c['field']=='rotation':axes[1].plot([s['time'] for s in c['snapshots']],[(s['J_mean']-1)*100 for s in c['snapshots']],'o-',label=f'dt = {c["dt"]:g} s')
axes[1].axhline(0,color='black',ls='--',lw=1,label='Exact rotation');axes[1].set(xlabel='Time (s)',ylabel='Mean volume change (%)',title='Rotation: finite-step volume drift');axes[1].legend();axes[1].grid(alpha=.2)
save(fig,'motion-errors',True)
corners=np.array(list(itertools.product((-.5,.5),repeat=3)));edges=[(i,j) for i in range(8) for j in range(i+1,8) if sum(corners[i]!=corners[j])==1]
def geometry(ax,s):
 q=corners@np.array(s['F']).T
 for i,j in edges:
  ax.plot(*corners[[i,j]].T,color='#9b9b9b',ls='--',lw=.8)
  ax.plot(*q[[i,j]].T,color='#166b90',lw=1.6)
 ax.set(xlim=(-.8,.8),ylim=(-.8,.8),zlim=(-.8,.8),xlabel='x',ylabel='y',zlabel='z');ax.set_box_aspect((1,1,1));ax.view_init(22,-58)
 ax.set_title(s['name']+f'\nJ = {s["J"]:.6f}; p = {s["pressure"]/1000:.3f} kPa',fontsize=10)
def heat(ax,s):
 t=np.array(s['tau'])/1000;im=ax.imshow(t,cmap='RdBu_r',vmin=-60,vmax=60)
 for i in range(3):
  for j in range(3):ax.text(j,i,f'{t[i,j]:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(t[i,j])>40 else 'black')
 ax.set(xticks=range(3),yticks=range(3),xticklabels=['x','y','z'],yticklabels=['x','y','z'],title='Shape stress (kPa)');return im
for s in data['stress']:
 fig=plt.figure(figsize=(8,3.8),layout='constrained');geometry(fig.add_subplot(121,projection='3d'),s);ax=fig.add_subplot(122);im=heat(ax,s);fig.colorbar(im,ax=ax,shrink=.8);save(fig,'stress-'+s['name'])
groups=[data['stress'][:3],data['stress'][3:7],data['stress'][7:]]
for n,group in enumerate(groups,1):
 fig=plt.figure(figsize=(8,3*len(group)),layout='constrained');grid=fig.add_gridspec(len(group),2)
 for row,s in enumerate(group):geometry(fig.add_subplot(grid[row,0],projection='3d'),s);heat(fig.add_subplot(grid[row,1]),s)
 fig.suptitle('Prescribed deformation states | reference cube dashed\nGeometry is illustrative; stresses are native kernel outputs',fontsize=11)
 save(fig,f'stress-group{n}',True)
fig,ax=plt.subplots(figsize=(7,4),layout='constrained');eps=np.array([1e-4,1e-5,1e-6])
for key,label,color in [('native_relative','Native stress finite difference','#166b90'),('independent_relative','Independent stress finite difference','#c6531a')]:
 values=np.array([[x[key] for x in s['tangent']] for s in data['stress']]);ax.loglog(eps,values.max(0),'o-',color=color,label=label+' (maximum)');ax.fill_between(eps,values.min(0),values.max(0),color=color,alpha=.15)
ax.set(xlabel='Central-difference perturbation',ylabel='Relative Frobenius tangent discrepancy',title='Tangent check across all 11 base states');ax.legend(fontsize=8);ax.grid(alpha=.2,which='both');save(fig,'tangent',True)
(D/'figure-manifest.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matplotlib=matplotlib.__version__,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')}),indent=2))

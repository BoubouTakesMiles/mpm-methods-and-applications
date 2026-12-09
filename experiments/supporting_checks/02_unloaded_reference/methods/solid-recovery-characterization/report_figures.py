from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'derived';P=R.parent/'report-draft/figures';data=json.loads((D/'results.json').read_text());by={x['case']['id']:x for x in data['cases']}
plt.rcParams.update({'font.size':10,'axes.titlesize':10,'savefig.dpi':200})
labels={'stretch05-apic':'5%, APIC, 32 cells/axis, dt 0.2 ms','stretch10-apic':'10%, APIC, 32 cells/axis, dt 0.2 ms','stretch10-halfdt':'10%, APIC, 32 cells/axis, dt 0.1 ms','stretch10-refined':'10%, APIC, 64 cells/axis, dt 0.1 ms','stretch10-blend05':'10%, 5% PIC blend, 32 cells/axis, dt 0.1 ms','rest-control':'Unloaded control, APIC, 32 cells/axis'}
def states(names,filename):
 fig,axes=plt.subplots(len(names),4,figsize=(10.6,2.9*len(names)),squeeze=False,layout='constrained')
 corner=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*.0625+.5
 for row,name in enumerate(names):
  result=by[name];c=result['case'];n=c['np'];times=np.loadtxt(R/'runs'/f'{name}.frames.csv',delimiter=',',skiprows=1,ndmin=2)[:,1];a=np.memmap(R/'runs'/f'{name}.bin',dtype='<f8',mode='r').reshape(len(times),n**3,37)
  ids=[0]+[int(np.argmin(abs(times-result[k]['time']))) if result[k] is not None else 0 for k in ('first_contraction','first_rebound')]+[len(times)-1]
  mask=np.arange(n**3)%n==n//2-1
  for col,j in enumerate(ids):
   ax=axes[row,col];frame=a[j];J=np.linalg.det(frame[:,6:15].reshape(-1,3,3));ax.plot(corner[:,0],corner[:,1],'--',color='grey',lw=.8)
   im=ax.scatter(frame[mask,0],frame[mask,1],c=J[mask],cmap='RdBu_r',vmin=.95,vmax=1.05,s=12,edgecolors='#555555',linewidths=.3)
   ax.set(xlim=(.415,.585),ylim=(.415,.585),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f'{["Initial","First contraction","First rebound","Final"][col]} | {times[j]*1000:g} ms')
  method='APIC' if c['transfer']==0 else '5% PIC blend'
  axes[row,0].set_title(f'{100*(c["stretch"]-1):g}% stretch | {method}\nn = {c["n"]}, dt = {1000*c["dt"]:g} ms\nInitial | 0 ms',fontsize=9)
 fig.colorbar(im,ax=axes.ravel().tolist(),label='Local elastic volume ratio J',shrink=.7,extend='both')
 fig.savefig(P/filename,bbox_inches='tight');plt.close(fig)
states(['stretch05-apic','stretch10-apic','stretch10-halfdt'],'solid-recovery-states-a.png')
states(['stretch10-refined','stretch10-blend05'],'solid-recovery-states-b.png')
states(['rest-control'],'solid-recovery-control.png')
fig,axes=plt.subplots(2,1,figsize=(8.5,6.5),layout='constrained')
for name in labels:
 if name=='rest-control':continue
 t=np.loadtxt(D/f'{name}.csv',delimiter=',',skiprows=1);c=by[name]['case'];axes[0].plot(t[:,0]*1000,t[:,1]*100,label=labels[name]);axes[1].plot(t[:,0]*1000,t[:,1]/(c['stretch']-1),label=labels[name])
for ax in axes:ax.set_xlabel('Time after release (ms)');ax.grid(alpha=.2);ax.axhline(0,color='grey',lw=.7)
axes[0].set_ylabel('Fitted axial strain (%)');axes[1].set_ylabel('Strain / initial strain');axes[0].legend(fontsize=8,loc='upper right',ncol=1)
fig.savefig(P/'solid-recovery-response.png',bbox_inches='tight');plt.close(fig)
comparisons={}
for label,a,b in [('time_step','stretch10-apic','stretch10-halfdt'),('spatial','stretch10-halfdt','stretch10-refined'),('transfer','stretch10-halfdt','stretch10-blend05')]:
 ta=np.loadtxt(D/f'{a}.csv',delimiter=',',skiprows=1);tb=np.loadtxt(D/f'{b}.csv',delimiter=',',skiprows=1);assert np.allclose(ta[:,0],tb[:,0]);comparisons[label]=dict(a=a,b=b,axial_trace_rms_difference=float(np.sqrt(np.mean((ta[:,1]-tb[:,1])**2))),first_rebound_retention=[by[x]['first_rebound']['initial_strain_ratio'] for x in (a,b)])
(D/'comparisons.json').write_text(json.dumps(comparisons,indent=2))

from pathlib import Path
import json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'derived';(D/'figures').mkdir(exist_ok=True);cfg=json.loads((R/'protocol.json').read_text());prov=json.loads((R/'provenance.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();ref=np.load(D/'reference-1024.npz');refmeta=json.loads((D/'reference.json').read_text());results=[];cache={}
assert all(sha(R/p)==h for c in prov['cases'] for p,h in c['raw_hashes'].items());plt.rcParams.update({'font.size':10,'savefig.dpi':180})
def temp(e):return 300+np.minimum(e,0)/100+np.maximum(e-2000,0)/100
for c in cfg['cases']:
 name=c['id']
 if name not in [q['id'] for q in prov['cases']]:continue
 status=dict(line.split('=',1) for line in (R/'runs'/f'{name}.status.txt').read_text().splitlines());meta=np.loadtxt(R/'runs'/f'{name}.frames.csv',delimiter=',',skiprows=1,ndmin=2);a=np.memmap(R/'runs'/f'{name}.bin',dtype='<f8',mode='r').reshape(len(meta),int(status['particles']),38);assert np.isfinite(a).all();cold=a[0,:,35]==0;m=a[0,:,33];V=a[0,:,34];area=.0625**2;E0=np.sum(m*a[0,:,36]);scale=np.sum(m*abs(a[0,:,36]));initial=a[0,:,:3].copy();rows=[];profiles=[]
 for f,info in zip(a,meta):
  fraction=np.clip(f[:,36]/2000,0,1);temperature=temp(f[:,36]);energy=np.sum(m*f[:,36]);J=np.linalg.det(f[:,6:15].reshape(-1,3,3))*np.linalg.det(f[:,15:24].reshape(-1,3,3));speed=np.sqrt(np.average(np.sum(f[cold,3:6]**2,axis=1),weights=m[cold]));disp=np.sqrt(np.average(np.sum((f[cold,:3]-initial[cold])**2,axis=1),weights=m[cold]));depth=np.sum(V[cold]*fraction[cold])/area
  rows.append([*info,depth,np.average(fraction[cold],weights=m[cold]),np.average(f[cold,35],weights=m[cold]),np.average(fraction,weights=m),np.average(f[:,35],weights=m),energy,energy-E0,temperature.min(),temperature.max(),speed,disp,np.sum(V*J)/np.sum(V),np.max(np.linalg.norm(f[:,6:15].reshape(-1,3,3)-np.eye(3),axis=(1,2))),np.min(f[:,1]-.5*np.cbrt(V)-.46875)])
 tr=np.array(rows);fields=['stage','step','time','imposed_enthalpy','cold_equivalent_melted_depth','cold_liquid_fraction','cold_mechanical_liquid_fraction','total_liquid_fraction','total_mechanical_liquid_fraction','energy_J','energy_change_J','temperature_min','temperature_max','cold_rms_speed','cold_rms_displacement','volume_ratio','Fe_identity_max','floor_reference_gap'];np.savetxt(D/f'{name}.csv',tr,delimiter=',',header=','.join(fields),comments='');cache[name]=(tr,a,meta,cold)
 r=dict(case=c,status=status,last_saved_time=float(tr[-1,2]),final_cold_equivalent_depth=float(tr[-1,4]),final_cold_liquid_fraction=float(tr[-1,5]),final_cold_mechanical_liquid_fraction=float(tr[-1,6]),max_energy_change_J=float(np.max(abs(tr[:,10]))),max_energy_change_over_initial_absolute_energy=float(np.max(abs(tr[:,10]))/scale),temperature_range=[float(tr[:,11].min()),float(tr[:,12].max())],final_cold_rms_speed=float(tr[-1,13]),final_cold_rms_displacement=float(tr[-1,14]),volume_ratio_range=[float(tr[:,15].min()),float(tr[:,15].max())],mass_unchanged=bool(np.all(a[:,:,33]==m)),stationary_max_displacement=float(np.max(np.abs(a[meta[:,0]==0,:,:3]-initial))) if np.any(meta[:,0]==0) else None)
 if c['mode']!=2:
  idx=np.where(meta[:,0]==0)[0][-1];t=meta[idx,2];ri=int(np.argmin(abs(ref['time']-t))) if c['k'] else 0;reference=ref['enthalpy'][ri];reference_depth=ref['melted_depth'][ri];eref=np.interp(initial[:,0],ref['x'],reference);fraction=np.clip(a[idx,:,36]/2000,0,1)
  r.update(conditioned_cold_depth=float(tr[idx,4]),reference_depth=float(reference_depth),depth_error=float(tr[idx,4]-reference_depth),temperature_rms_vs_reference=float(np.sqrt(np.mean((temp(a[idx,:,36])-temp(eref))**2))),fraction_rms_vs_reference=float(np.sqrt(np.mean((fraction-np.clip(eref/2000,0,1))**2))),conditioned_cold_liquid_fraction=float(tr[idx,5]),conditioned_cold_mechanical_liquid_fraction=float(tr[idx,6]))
  stationary=tr[meta[:,0]==0];reference_trace=np.interp(stationary[:,2],ref['time'],ref['melted_depth']) if c['k'] else np.zeros(len(stationary));r['max_stationary_depth_error']=float(np.max(abs(stationary[:,4]-reference_trace)))
  xlevels=np.unique(initial[:,0]);profile=np.array([[x,np.mean(a[idx,initial[:,0]==x,36]),np.mean(fraction[initial[:,0]==x]),np.mean(a[idx,initial[:,0]==x,35])] for x in xlevels]);np.savetxt(D/f'{name}-profile.csv',profile,delimiter=',',header='reference_x,mean_enthalpy,mean_liquid_fraction,mean_mechanical_liquid',comments='')
  if c['mode']==1:r['release_min_floor_reference_gap']=float(tr[tr[:,0]==1,17].min())
 else:r['cycle_outputs']=[dict(enthalpy=float(tr[j,3]),temperature=float(tr[j,11]),liquid_fraction=float(tr[j,7]),mechanical_liquid_fraction=float(tr[j,8]),Fe_identity_max=float(tr[j,16])) for j in np.where(meta[:,0]==3)[0]]
 results.append(r);print(name,json.dumps({k:r.get(k) for k in ('conditioned_cold_depth','depth_error','conditioned_cold_mechanical_liquid_fraction','final_cold_liquid_fraction','final_cold_mechanical_liquid_fraction','final_cold_rms_displacement','max_energy_change_J')}),flush=True)
 zlevels=np.unique(initial[:,2]);mask=initial[:,2]==zlevels[len(zlevels)//2-1]
 if c['mode']==2:choices=np.where(meta[:,0]==3)[0].tolist()
 elif c['mode']==1:release=np.where(meta[:,0]==1)[0];choices=[0,int(release[0]) if len(release) else len(meta)//2,len(meta)-1]
 else:choices=[0,len(meta)//2,len(meta)-1]
 fig,axes=plt.subplots(1,len(choices),figsize=(12 if c['mode']==2 else 11.2,2.9),layout='constrained');axes=np.atleast_1d(axes)
 for ax,j in zip(axes,choices):
  f=a[j];fraction=np.clip(f[:,36]/2000,0,1)
  for phase,marker in [(0,'s'),(1,'o')]:
   sel=mask&(f[:,35]==phase);im=ax.scatter(f[sel,0],f[sel,1],c=fraction[sel],cmap='coolwarm',vmin=0,vmax=1,s=15,marker=marker,edgecolors='#555555',linewidths=.2)
  title=f't = {meta[j,2]:.2f} s' if c['mode']!=2 else f'e = {meta[j,3]:.0f}\nphase = {int(a[j,0,35])}'
  ax.set(xlim=(.3,.7),ylim=(.42,.58),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=title)
  if c['mode']==1 and meta[j,0]==1:ax.axhline(.46875,color='black',lw=1)
 fig.colorbar(im,ax=axes.tolist(),label='Thermodynamic liquid fraction',shrink=.65);fig.suptitle(name+' | squares: mechanical solid; circles: mechanical liquid'+(' | INCOMPLETE' if status['error'] else ''));fig.savefig(D/'figures'/f'{name}.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
axs[0].plot(ref['time'],ref['melted_depth']*1000,'k--',label='1D reference (1024 cells)');axs[1].plot(ref['x'],np.clip(ref['enthalpy'][-1]/2000,0,1),'k--',label='1D reference')
for r in results:
 c=r['case'];name=c['id']
 if c['mode']!=0:continue
 tr,a,meta,cold=cache[name];axs[0].plot(tr[:,2],tr[:,4]*1000,label=name);p=np.loadtxt(D/f'{name}-profile.csv',delimiter=',',skiprows=1);axs[1].plot(p[:,0],p[:,2],'.-',label=name)
axs[0].set(xlabel='Time (s)',ylabel='Equivalent melted depth of initial solid (mm)');axs[1].set(xlabel='Reference x (m)',ylabel='Cross-section mean liquid fraction at 2 s')
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.savefig(D/'figures/front-response.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for r in results:
 c=r['case'];name=c['id']
 if c['mode']!=1:continue
 tr=cache[name][0];tr=tr[tr[:,0]==1]
 if not len(tr):continue
 axs[0].plot((tr[:,2]-2)*1000,tr[:,5],label=name+' latent fraction');axs[0].plot((tr[:,2]-2)*1000,tr[:,6],'--',label=name+' mechanical liquid');axs[1].plot((tr[:,2]-2)*1000,tr[:,14]*1000,label=name)
axs[0].set(xlabel='Time after release (ms)',ylabel='Fraction of initially solid mass');axs[1].set(xlabel='Time after release (ms)',ylabel='RMS displacement of initially solid particles (mm)')
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.savefig(D/'figures/release-response.png');plt.close(fig)
(D/'results.json').write_text(json.dumps(dict(cases=results,reference=refmeta,analysis_sha256=sha(Path(__file__)),software=dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__),raw_hashes_verified=True,depth_definition='Integral of latent liquid fraction over initially cold material divided by initial cross-section. It is an equivalent volume-based depth, not a sharp front position.',phase_definition='Mechanical label stays at previous phase while0<e<L. Latent fraction is clamp(e/L,0,1).',cycle_energy='Externally prescribed enthalpies; global energy changes in cycle cases are inputs, not conservation errors.'),indent=2))

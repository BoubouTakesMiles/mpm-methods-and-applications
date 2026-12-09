from pathlib import Path
import json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'derived';(D/'figures').mkdir(exist_ok=True);cfg=json.loads((R/'protocol.json').read_text());prov=json.loads((R/'provenance.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(R/p)==h for c in prov['cases'] for p,h in c['raw_hashes'].items())
plt.rcParams.update({'font.size':10,'savefig.dpi':180});results=[];traces={}
for c in cfg['cases']:
 name=c['id']
 if name not in [q['id'] for q in prov['cases']]:continue
 f=np.loadtxt(R/'runs'/f'{name}.frames.csv',delimiter=',',skiprows=1,ndmin=2);count=c['np']**3
 a=np.memmap(R/'runs'/f'{name}.bin',dtype='<f8',mode='r').reshape(len(f),count,37);labels=np.fromfile(R/'runs'/f'{name}.labels.bin',dtype='<i4').reshape(len(f),count)
 assert np.isfinite(a).all();n=c['np'];coord=(np.arange(n)+.5)*.125/n-.0625;X=np.stack(np.meshgrid(coord,coord,coord,indexing='ij'),axis=-1).reshape(-1,3);direction=np.array([np.cos(c['angle']),np.sin(c['angle']),0]);left=X[:,0]<0;right=~left
 status=dict(x.split('=',1) for x in (R/'runs'/f'{name}.status.txt').read_text().splitlines());rows=[]
 for frame,meta,labs in zip(a,f,labels):
  x=frame[:,:3];v=frame[:,3:6];Fe=frame[:,6:15].reshape(-1,3,3);Fp=frame[:,15:24].reshape(-1,3,3);sv=np.linalg.svd(Fe,compute_uv=False);m=frame[:,33];centre=np.average(x,axis=0,weights=m);A=(x-centre).T@X@np.linalg.inv(X.T@X)
  plastic=np.linalg.norm(Fp-np.eye(3),axis=(1,2));sep=(x[right].mean(0)-x[left].mean(0))@direction;vl=v[left].mean(0)@direction;vr=v[right].mean(0)@direction
  dispersion=np.sqrt((np.sum((v[left]-v[left].mean(0))**2)+np.sum((v[right]-v[right].mean(0))**2))/count)
  rows.append([*meta,A[0,0]-1,np.mean(Fp[:,0,0])-1,np.max(plastic),np.mean(plastic>1e-8),np.sqrt(np.mean(np.sum(v*v,axis=1))),np.linalg.norm(centre-.5),np.mean(np.linalg.det(Fe)*np.linalg.det(Fp)),sv.min(),sv.max(),sep,vl,vr,dispersion,len(np.unique(labs)),np.linalg.norm(np.sum(m[:,None]*v,axis=0)),np.max(np.abs(np.linalg.det(Fp)-1))])
 tr=np.array(rows);fields=['stage','step','time','imposed_stretch','axial_strain','mean_Fp_xx_minus1','max_Fp_identity_norm','yielded_fraction','rms_speed','com_drift','volume_ratio','Fe_singular_min','Fe_singular_max','half_separation','left_velocity','right_velocity','half_velocity_dispersion','saved_groups','total_momentum_norm','Fp_det_error'];np.savetxt(D/f'{name}.csv',tr,delimiter=',',header=','.join(fields),comments='');traces[name]=tr
 free=tr[tr[:,0]==1];load=tr[tr[:,0]==0];last=free[free[:,2]>=max(0,free[-1,2]-.02)] if len(free) else tr[-1:];changed=load[load[:,6]>1e-8]
 brittlepath=R/'runs'/f'{name}.brittle.jsonl';br=[json.loads(l) for l in brittlepath.read_text().splitlines()] if brittlepath.exists() else []
 event=next((r for r in br if len(r['sizes'])>1),None)
 r=dict(case=c,status=status,first_saved_irreversible_loading_stretch=None if not len(changed) else float(changed[0,3]),release_Fp_xx_minus1=float(free[0,5]) if len(free) else None,final_Fp_xx_minus1=float(tr[-1,5]),max_Fp_change=float(tr[:,6].max()),final_yielded_fraction=float(tr[-1,7]),final_axial_strain=float(tr[-1,4]),late_axial_strain_mean=float(last[:,4].mean()),late_axial_strain_range=[float(last[:,4].min()),float(last[:,4].max())],final_rms_speed=float(tr[-1,8]),max_com_drift=float(tr[:,9].max()),volume_range=[float(tr[:,10].min()),float(tr[:,10].max())],max_Fp_det_error=float(tr[:,19].max()),max_momentum=float(tr[:,18].max()),first_split=event,final_brittle=br[-1] if br else None,final_saved_groups=int(tr[-1,17]),initial_half_separation=float(tr[0,13]),final_half_separation=float(tr[-1,13]),final_half_velocities=tr[-1,14:16].tolist(),final_half_velocity_dispersion=float(tr[-1,16]),mass_unchanged=bool(np.all(a[:,:,33]==a[0,:,33])),phase_unchanged=bool(np.all(a[:,:,35]==0)),enthalpy_unchanged=bool(np.all(a[:,:,36]==-1000)))
 if c['mode']:
  fragment_stats=[]
  for gid in np.unique(labels[-1]):
   select=labels[-1]==gid;vel=a[-1,select,3:6];mean=vel.mean(0)
   fragment_stats.append(dict(group=int(gid),particles=int(select.sum()),centre=a[-1,select,:3].mean(0).tolist(),mean_velocity=mean.tolist(),axial_velocity=float(mean@direction),internal_rms_speed=float(np.sqrt(np.mean(np.sum((vel-mean)**2,axis=1))))))
  r['final_fragment_stats']=fragment_stats
  r['last_break_time']=next((q['time'] for q in reversed(br) if q['new_broken']),None)
 results.append(r);print(name,json.dumps({k:r[k] for k in (('release_Fp_xx_minus1','late_axial_strain_mean','late_axial_strain_range','final_rms_speed') if not c['mode'] else ('first_split','final_saved_groups','final_half_velocities','final_half_velocity_dispersion'))}),flush=True)
 # Render every experiment from its saved particles, never schematic substitutes.
 if not c['mode']:release=np.where(f[:,0]==1)[0][0];choices=[0,release,min(release+25,len(f)-1),len(f)-1]
 else:choices=[0,min(10,len(f)-1),len(f)//2,len(f)-1]
 fig,axs=plt.subplots(1,4,figsize=(11.4,3.3),layout='constrained');mask=X[:,2]==coord[n//2-1]
 for ax,j in zip(axs,choices):
  if c['mode']:
   colors=labels[j,mask]
   if j==0:ax.scatter(a[j,mask,0],a[j,mask,1],color='#888888',s=10,linewidths=.25,edgecolors='#444444')
   else:ax.scatter(a[j,mask,0],a[j,mask,1],c=colors,cmap='tab20',vmin=0,vmax=max(1,labels.max()),s=10,linewidths=.25,edgecolors='#444444')
  else:
   colors=np.linalg.norm(a[j,:,15:24].reshape(-1,3,3)-np.eye(3),axis=(1,2));im=ax.scatter(a[j,mask,0],a[j,mask,1],c=colors[mask],cmap='viridis',vmin=0,vmax=.4,s=14,linewidths=.25,edgecolors='#555555')
  ax.set(xlim=(.36,.64),ylim=(.36,.64),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=('Unloaded start' if j==0 else f'Free time {f[j,2]*1000:.1f} ms'))
  if not c['mode'] and j==choices[1]:ax.set_title(f'Release: {100*(c["stretch"]-1):+.0f}% imposed')
 if not c['mode']:fig.colorbar(im,ax=axs,shrink=.7,label='Plastic change ||Fp - I||',extend='max')
 fig.suptitle(name+(' | colours show solver groups at each saved state' if c['mode'] else ' | tracked particle layer'))
 fig.savefig(D/'figures'/f'{name}.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for r in results:
 c=r['case'];tr=traces[c['id']]
 if c['mode'] or 'halfdt' in c['id']:continue
 load=tr[tr[:,0]==0];free=tr[tr[:,0]==1];axs[0].plot(100*(load[:,3]-1),100*load[:,5],label=f'{100*(c["stretch"]-1):+.0f}%');axs[1].plot(free[:,2]*1000,100*free[:,4],label=f'{100*(c["stretch"]-1):+.0f}%')
axs[0].set(xlabel='Imposed axial strain (%)',ylabel='Plastic axial component Fp_xx - 1 (%)',title='Onset of irreversible change');axs[1].set(xlabel='Time after release (ms)',ylabel='Fitted axial strain (%)',title='Recovery about a changed shape')
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(D/'figures/plastic-response.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for r in results:
 c=r['case'];tr=traces[c['id']]
 if not c['mode']:continue
 axs[0].plot(tr[:,2]*1000,(tr[:,13]-tr[0,13])*1000,label=c['id']);axs[1].plot(tr[:,2]*1000,tr[:,15],label=c['id'])
axs[0].set(xlabel='Free time (ms)',ylabel='Increase in half-centroid separation (mm)',title='Separation after the initial pull');axs[1].set(xlabel='Free time (ms)',ylabel='Right-half mean axial speed (m/s)',title='Motion retained after release')
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.savefig(D/'figures/fragment-response.png');plt.close(fig)
(D/'results.json').write_text(json.dumps(dict(cases=results,analysis_sha256=sha(Path(__file__)),software=dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__),raw_hashes_verified=True,late_window='Last 20ms of saved free motion; mean and range are observational summaries, not asserted equilibrium strain.'),indent=2))

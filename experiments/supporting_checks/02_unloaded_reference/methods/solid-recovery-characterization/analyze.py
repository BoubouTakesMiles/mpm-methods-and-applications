from pathlib import Path
import json,hashlib,sys
import numpy as np
import scipy
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'derived';D.mkdir(exist_ok=True);(D/'figures').mkdir(exist_ok=True)
cfg=json.loads((R/'protocol.json').read_text());prov=json.loads((R/'provenance.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(R/n)==v for c in prov['cases'] for n,v in c['raw_hashes'].items())
plt.rcParams.update({'font.size':10,'savefig.dpi':180,'axes.titlesize':11})
I=np.eye(3);results=[];cache={}
for c in cfg['cases']:
 if c['id'] not in [p['id'] for p in prov['cases']]:continue
 name=c['id'];frames=np.loadtxt(R/'runs'/f'{name}.frames.csv',delimiter=',',skiprows=1,ndmin=2);n=c['np'];count=n**3
 a=np.memmap(R/'runs'/f'{name}.bin',dtype='<f8',mode='r').reshape(len(frames),count,37)
 assert np.isfinite(a).all()
 coord=(np.arange(n)+.5)*cfg['width']/n-cfg['width']/2
 X=np.stack(np.meshgrid(coord,coord,coord,indexing='ij'),axis=-1).reshape(-1,3);XXinv=np.linalg.inv(X.T@X)
 trace=[]
 for frame,(_,t) in zip(a,frames):
  x=frame[:,:3];v=frame[:,3:6];F=frame[:,6:15].reshape(-1,3,3);Fp=frame[:,15:24].reshape(-1,3,3);C=frame[:,24:33].reshape(-1,3,3);m=frame[:,33];V=frame[:,34]
  centre=np.average(x,axis=0,weights=m);A=(x-centre).T@X@XXinv;fit=X@A.T+centre;sv=np.linalg.svd(F,compute_uv=False);J=np.linalg.det(F);Jp=np.linalg.det(Fp)
  shape_energy=np.sum(V*cfg['mu']*np.sum((sv/np.cbrt(J)[:,None]-1)**2,axis=1));bulk_energy=np.sum(V*.5*cfg['bulk']*(J-1)**2)
  kinetic=.5*np.sum(m*np.sum(v*v,axis=1));affine_kinetic=np.sum(m*np.sum(C*C,axis=(1,2)))/(6*c['n']**2)
  trace.append([t,A[0,0]-1,A[1,1]-1,A[2,2]-1,np.sqrt(np.mean(np.sum((x-fit)**2,axis=1))),np.sum(V*J*Jp)/np.sum(V),np.max(np.linalg.norm(Fp-I,axis=(1,2))),np.linalg.norm(centre-.5),np.sqrt(np.sum(m*np.sum(v*v,axis=1))/np.sum(m)),kinetic,affine_kinetic,shape_energy,bulk_energy,J.min(),J.max(),np.max(np.linalg.norm(v,axis=1)),np.sum(m),np.max(np.abs(frame[:,35])),np.max(np.abs(frame[:,36]+1000))])
 trace=np.array(trace);fields=['time','axial_strain','transverse_y','transverse_z','nonaffine_rms_m','volume_ratio','Fp_identity_max','centre_drift_m','rms_speed','particle_KE','affine_KE','shape_energy','bulk_energy_proxy','J_min','J_max','max_speed','mass','phase_error','enthalpy_error']
 np.savetxt(D/f'{name}.csv',trace,delimiter=',',header=','.join(fields),comments='')
 strain=trace[:,1];t=trace[:,0];cross=np.where((strain[:-1]>0)&(strain[1:]<=0))[0];zero=None
 if len(cross):j=cross[0];zero=float(t[j]-strain[j]*(t[j+1]-t[j])/(strain[j+1]-strain[j]))
 prominence=max((c['stretch']-1)*.02,1e-8);mins=find_peaks(-strain,prominence=prominence)[0];maxs=find_peaks(strain,prominence=prominence)[0]
 firstmin=int(mins[0]) if len(mins) else None;rebounds=maxs[maxs>firstmin] if firstmin is not None else np.array([],int);firstmax=int(rebounds[0]) if len(rebounds) else None
 status=dict(line.split('=',1) for line in (R/'runs'/f'{name}.status.txt').read_text().splitlines())
 diag=np.loadtxt(R/'runs'/f'{name}.steps.csv',delimiter=',',skiprows=1,ndmin=2) if int(status['completed_steps']) else np.empty((0,9))
 result=dict(case=c,status=status,first_zero_time=zero,first_contraction=None if firstmin is None else dict(time=float(t[firstmin]),strain=float(strain[firstmin])),first_rebound=None if firstmax is None else dict(time=float(t[firstmax]),strain=float(strain[firstmax]),initial_strain_ratio=float(strain[firstmax]/(c['stretch']-1))),positive_peaks=[dict(time=float(t[j]),strain=float(strain[j])) for j in maxs],negative_peaks=[dict(time=float(t[j]),strain=float(strain[j])) for j in mins],final_axial_strain=float(strain[-1]),final_rms_speed=float(trace[-1,8]),max_nonaffine_rms_m=float(trace[:,4].max()),volume_ratio_range=[float(trace[:,5].min()),float(trace[:,5].max())],max_Fp_change=float(trace[:,6].max()),max_centre_drift_m=float(trace[:,7].max()),initial_elastic_energy=float(trace[0,11]+trace[0,12]),final_energy_proxy=float(trace[-1,9]+trace[-1,11]+trace[-1,12]),final_energy_with_affine_proxy=float(trace[-1,9:13].sum()),max_phase_error=float(trace[:,17].max()),max_enthalpy_error=float(trace[:,18].max()),completed_time=float(int(status['completed_steps'])*c['dt']),saved_final_time=float(t[-1]),last_step_diagnostics=None if not len(diag) else diag[-1].tolist())
 choices=[0,firstmin if firstmin is not None else len(t)//3,firstmax if firstmax is not None else 2*len(t)//3,len(t)-1];cache[name]=(trace,a,X,choices)
 results.append(result);print(name,json.dumps({k:result[k] for k in ('completed_time','first_zero_time','first_contraction','first_rebound','final_axial_strain','final_rms_speed','volume_ratio_range','max_Fp_change')}))
 # Each configuration has its own actual-state image, including the rest control.
 fig,axes=plt.subplots(1,4,figsize=(11.2,3.2),layout='constrained');mask=X[:,2]==coord[n//2-1];corner=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*.0625+.5
 for ax,j in zip(axes,choices):
  frame=a[j];J=np.linalg.det(frame[:,6:15].reshape(-1,3,3));ax.plot(corner[:,0],corner[:,1],'--',color='grey',lw=1)
  im=ax.scatter(frame[mask,0],frame[mask,1],c=J[mask],cmap='RdBu_r',vmin=.95,vmax=1.05,s=12,edgecolors='#555555',linewidths=.3)
  ax.set(xlim=(.415,.585),ylim=(.415,.585),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f't = {t[j]:.4f} s\naxial strain = {100*strain[j]:.2f}%')
 fig.colorbar(im,ax=axes,label='Elastic volume ratio J',shrink=.7,extend='both');fig.suptitle(name+' | one tracked particle layer; dashed unloaded reference')
 fig.savefig(D/'figures'/f'{name}.png',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(10.5,7),layout='constrained')
for result in results:
 name=result['case']['id']
 if name=='rest-control':continue
 tr=cache[name][0];t=tr[:,0];axes[0,0].plot(t*1000,tr[:,1]*100,label=name);axes[0,1].plot(t*1000,tr[:,1]/(result['case']['stretch']-1),label=name);axes[1,0].plot(t*1000,(tr[:,5]-1)*100,label=name);axes[1,1].plot(t*1000,tr[:,4]*1000,label=name)
for ax in axes.flat:ax.set_xlabel('Time after release (ms)');ax.grid(alpha=.2)
axes[0,0].set(title='Does the block recover and oscillate?',ylabel='Fitted axial strain (%)');axes[0,1].set(title='Initial-strain-normalized response',ylabel='Axial strain / initial strain');axes[1,0].set(title='Represented volume change',ylabel='Volume change (%)');axes[1,1].set(title='Departure from a uniform affine shape',ylabel='RMS non-affine displacement (mm)')
axes[0,0].legend(fontsize=8);fig.savefig(D/'figures/recovery-comparison.png',bbox_inches='tight');plt.close(fig)
summary=dict(protocol_sha256=sha(R/'protocol.json'),analysis_sha256=sha(Path(__file__)),software=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__),cases=results,energy_interpretation='Particle KE and local constitutive energy are diagnostics; the sum is not asserted to equal the exact discrete solver objective. Affine KE is separately shown, not silently counted as particle translation.',peaks='Saved-state extrema with prominence 2% of initial axial strain; raw traces preserve all samples. No continuum frequency reference.',raw_hashes_verified=True)
(D/'results.json').write_text(json.dumps(summary,indent=2))

from pathlib import Path
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
R=Path(__file__).resolve().parents[1];W=R.parent;D=R/'derived';F=W/'report-draft/figures';results=[];traces={}
plt.rcParams.update({'font.size':10,'savefig.dpi':180})
for c in json.loads((R/'protocol.json').read_text())['cases']:
 p=R/'runs'/c['id'];sp=p.with_suffix('.status.txt')
 if not sp.exists():continue
 s=dict(l.split('=',1) for l in sp.read_text().splitlines());meta=np.loadtxt(p.with_suffix('.frames.csv'),delimiter=',',skiprows=1,ndmin=2);a=np.memmap(p.with_suffix('.bin'),dtype='<f8',mode='r').reshape(len(meta),int(s['particles']),c['fields']);assert np.isfinite(a).all()
 x0=a[0,:,:3];X=x0-x0.mean(0);m=a[0,:,33];mass=m.sum();v0=np.sum(m[:,None]*a[0,:,3:6],axis=0)/mass;com0=x0.mean(0);E0=.5*np.sum(m*np.sum(a[0,:,3:6]**2,axis=1));h=np.cbrt(a[0,:,34]);rows=[]
 for f,(_,t) in zip(a,meta):
  x=f[:,:3];v=f[:,3:6];Y=x-x.mean(0);A=np.linalg.lstsq(X,Y,rcond=None)[0].T;U,S,V=np.linalg.svd(A);rot=U@V;angle=np.arctan2(rot[1,0],rot[0,0]);energy=.5*np.sum(m*np.sum(v*v,axis=1));j=np.linalg.det(f[:,6:15].reshape(-1,3,3))*np.linalg.det(f[:,15:24].reshape(-1,3,3));rms=np.sqrt(np.sum(m*np.sum(v*v,axis=1))/mass);fp=np.max(np.abs(f[:,15:24]-a[0,:,15:24]));extent=np.ptp(x,axis=0)+h.mean();comerr=np.linalg.norm(x.mean(0)-(com0+t*v0))
  rows.append([t,energy,rms,angle,*extent,np.average(j,weights=m),fp,comerr,A[0,0]*1.1-1,x[:,1].max()+h.mean()/2-.25])
 tr=np.array(rows);tr[:,3]=np.unwrap(tr[:,3]);traces[c['id']]=tr
 np.savetxt(D/f"{c['id']}.csv",tr,delimiter=',',header='time,particle_KE,rms_speed,angle_rad,extent_x,extent_y,extent_z,volume_ratio,Fp_change,COM_error,release_axial_strain,height_above_floor',comments='')
 peaks,_=find_peaks(tr[:,10],prominence=.002)
 r=dict(id=c['id'],family=c['family'],completed_steps=int(s['completed_steps']),requested_steps=int(s['requested_steps']),error=s['error'],final_time=float(tr[-1,0]),final_KE_ratio=float(tr[-1,1]/E0) if E0 else None,final_angle_deg=float(tr[-1,3]*180/np.pi),final_rms_speed=float(tr[-1,2]),final_extents=tr[-1,4:7].tolist(),volume_ratio_range=[float(tr[:,7].min()),float(tr[:,7].max())],max_Fp_change=float(tr[:,8].max()),max_COM_error=float(tr[:,9].max()),first_rebound_strain=float(tr[peaks[0],10]) if len(peaks) else None,snapshots={str(t):dict(time=float(tr[j,0]),height=float(tr[j,11]),width=float(tr[j,4]),rms_speed=float(tr[j,2])) for t in (.1,.3,1) if t<=tr[-1,0]+1e-8 for j in [int(np.argmin(abs(tr[:,0]-t)))]})
 results.append(r)
(D/'results.json').write_text(json.dumps(results,indent=2))
for family in ('rotation','release','viscosity'):
 fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
 for c in json.loads((R/'protocol.json').read_text())['cases']:
  if c['family']!=family or c['id'] not in traces:continue
  tr=traces[c['id']];label=c['id'].replace(family+'-','');label=('eta = '+label+' Pa s') if family=='viscosity' else label
  if family=='rotation':axs[0].plot(tr[:,0],tr[:,3]*180/np.pi,label=label);axs[1].plot(tr[:,0],tr[:,1]/tr[0,1],label=label)
  elif family=='release':axs[0].plot(1000*tr[:,0],100*tr[:,10],label=label);axs[1].plot(1000*tr[:,0],tr[:,2],label=label)
  else:axs[0].plot(tr[:,0],tr[:,11]*100,label=label);axs[1].plot(tr[:,0],tr[:,4]*100,label=label)
 labels={'rotation':['Fitted block rotation (degrees)','Particle kinetic energy / initial'],'release':['Axial strain (%)','RMS particle speed (m/s)'],'viscosity':['Height above floor (cm)','Particle-footprint width (cm)']}[family]
 for ax,y in zip(axs,labels):ax.set(xlabel='Time (ms)' if family=='release' else 'Time (s)',ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.savefig(F/f'showcase-{family}-response.png');plt.close(fig)
print(json.dumps(results,indent=2))

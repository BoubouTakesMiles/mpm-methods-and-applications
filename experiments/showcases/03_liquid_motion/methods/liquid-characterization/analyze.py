from pathlib import Path
import json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'derived';(D/'figures').mkdir(exist_ok=True);cfg=json.loads((R/'protocol.json').read_text());prov=json.loads((R/'provenance.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(R/p)==h for c in prov['cases'] for p,h in c['raw_hashes'].items());plt.rcParams.update({'font.size':10,'savefig.dpi':180});results=[];traces={}
if (R/'followup-protocol.json').exists():cfg['cases']+=json.loads((R/'followup-protocol.json').read_text())['cases']
for c in cfg['cases']:
 name=c['id']
 if name not in [q['id'] for q in prov['cases']]:continue
 status=dict(s.split('=',1) for s in (R/'runs'/f'{name}.status.txt').read_text().splitlines());count=int(status['particles']);meta=np.loadtxt(R/'runs'/f'{name}.frames.csv',delimiter=',',skiprows=1,ndmin=2);a=np.memmap(R/'runs'/f'{name}.bin',dtype='<f8',mode='r').reshape(len(meta),count,38);assert np.isfinite(a).all()
 liquid=a[0,:,35]==1;solid=~liquid;radius=.25/c['n'];initialV=np.sum(a[0,liquid,34]);m=a[0,:,33];mass=m.sum();centre0=np.sum(a[0,:,:3]*m[:,None],axis=0)/mass;v0=np.sum(a[0,:,3:6]*m[:,None],axis=0)/mass;momentum0=v0*mass;rows=[]
 for f,(_,t) in zip(a,meta):
  x=f[:,:3];v=f[:,3:6];Fe=f[:,6:15].reshape(-1,3,3);Fp=f[:,15:24].reshape(-1,3,3);vol=f[:,34]*np.linalg.det(Fe)*np.linalg.det(Fp);xl=x[liquid];vl=v[liquid];ml=m[liquid];centre=np.sum(x*m[:,None],axis=0)/mass;momentum=np.sum(v*m[:,None],axis=0)
  floor_gap=float(np.min(x[:,1]-radius-.25)) if c['mode']!=3 else float('nan');wall_gap=min(np.min(x[:,[0,2]]-radius-.25),np.min(.75-x[:,[0,2]]-radius)) if c['mode']<2 else float('nan')
  svel=np.average(v[solid,0],weights=m[solid]) if solid.any() else float('nan');lvel=np.average(vl[:,0],weights=ml);speed=np.sqrt(np.sum(ml*np.sum(vl*vl,axis=1))/ml.sum());shape=np.ptp(xl,axis=0)+2*radius
  rows.append([t,np.sum(vol[liquid])/initialV,speed,.5*np.sum(ml*np.sum(vl*vl,axis=1)),*shape,float(np.max(xl[:,1])+radius-.25),floor_gap,wall_gap,np.mean(f[liquid,37]),lvel,svel,np.linalg.norm(momentum-momentum0),np.linalg.norm(centre-(centre0+t*v0)),centre[0]-(centre0[0]+t*v0[0]),np.max(np.linalg.norm(v,axis=1)),np.min(vol/f[:,34]),np.max(vol/f[:,34]),np.average(vl[:,1],weights=ml)])
 tr=np.array(rows);fields=['time','liquid_volume_ratio','liquid_rms_speed','liquid_KE','extent_x','extent_y','extent_z','height_above_floor','floor_footprint_gap','side_footprint_gap','spray_fraction','liquid_mean_vx','solid_mean_vx','momentum_change_norm','ballistic_com_error','tangential_com_error','max_speed','Jtotal_min','Jtotal_max','liquid_mean_vy'];np.savetxt(D/f'{name}.csv',tr,delimiter=',',header=','.join(fields),comments='');traces[name]=tr
 def logs(suffix):
  paths=([R/'runs'/(name+suffix[1:])]+list((R/'runs').glob(name+'.'+suffix))) if suffix.startswith('*') else [R/'runs'/(name+suffix)]
  return [json.loads(l) for p in paths if p.exists() for l in p.read_text().splitlines()]
 projection=logs('*.projection.jsonl');native=logs('.mixed.jsonl')+logs('.connection.jsonl');spray=logs('.spray.jsonl');last=tr[tr[:,0]>=max(0,tr[-1,0]-.05)]
 r=dict(case=c,status=status,completed_time=float(int(status['completed_steps'])*c['dt']),initial_volume=float(initialV),final_volume_ratio=float(tr[-1,1]),volume_ratio_range=[float(tr[:,1].min()),float(tr[:,1].max())],final_rms_speed=float(tr[-1,2]),late_rms_speed_mean=float(last[:,2].mean()),final_extents=tr[-1,4:7].tolist(),final_height=float(tr[-1,7]),min_floor_footprint_gap=float(tr[:,8].min()) if c['mode']!=3 else None,min_side_footprint_gap=float(tr[:,9].min()) if c['mode']<2 else None,max_spray_fraction=float(tr[:,10].max()),final_liquid_vx=float(tr[-1,11]),final_solid_vx=float(tr[-1,12]) if solid.any() else None,max_momentum_change=float(tr[:,13].max()),max_ballistic_com_error=float(tr[:,14].max()),max_tangential_com_error=float(np.abs(tr[:,15]).max()),max_speed=float(tr[:,16].max()),cumulative_discarded_expansion_over_initial_volume=sum(q['discarded_volume_m3'] for q in projection)/initialV,projection_particle_events=sum(q['projected_particles'] for q in projection),native_records=len(native),native_max_residual_ratio=max((q['residual']/q['target'] for q in native),default=None),native_max_contact_residual=max((q.get('contact_residual',0) for q in native),default=None),mass_unchanged=bool(np.all(a[:,:,33]==a[0,:,33])),phase_unchanged=bool(np.all(a[:,:,35]==a[0,:,35])),enthalpy_unchanged=bool(np.all(a[:,:,36]==a[0,:,36])))
 if solid.any():
  inside=[]
  for f in a:
   shape=f[solid,6:15].reshape(-1,3,3)@f[solid,15:24].reshape(-1,3,3);dx=f[liquid,None,:3]-f[None,solid,:3];local=np.einsum('sij,lsj->lsi',np.linalg.inv(shape),dx);inside.append(int(np.any(np.max(np.abs(local),axis=2)<radius-1e-10,axis=1).sum()))
  r['max_liquid_centres_inside_solid_domains']=max(inside);r['final_liquid_centres_inside_solid_domains']=inside[-1]
  r['first_native_phase_contact_time']=next((q['time'] for q in native if q.get('phase_contact_pairs',0)>0),None)
 r['snapshots']={str(t):dict(time=float(tr[j,0]),rms_speed=float(tr[j,2]),width=float(tr[j,4]),height=float(tr[j,7])) for t in (.1,.2,.3,1.) if t<=tr[-1,0]+1e-10 for j in [int(np.argmin(abs(tr[:,0]-t)))]}
 results.append(r);print(name,json.dumps({k:r[k] for k in ('completed_time','final_volume_ratio','final_rms_speed','final_height','max_spray_fraction','cumulative_discarded_expansion_over_initial_volume','final_liquid_vx','final_solid_vx')}),flush=True)
 zlevels=np.unique(a[0,:,2]);mask=a[0,:,2]==zlevels[len(zlevels)//2-1];choices=[0,len(meta)//3,2*len(meta)//3,len(meta)-1];fig,axes=plt.subplots(1,4,figsize=(11.5,2.8),layout='constrained')
 for ax,j in zip(axes,choices):
  f=a[j];sel=mask&liquid;speed=np.linalg.norm(f[:,3:6],axis=1);im=ax.scatter(f[sel,0],f[sel,1],c=speed[sel],cmap='viridis',vmin=0,vmax=2,s=9,edgecolors='#555555',linewidths=.15)
  if solid.any():ax.scatter(f[mask&solid,0],f[mask&solid,1],color='tomato',s=10,edgecolors='#555555',linewidths=.15)
  if c['mode']!=3:ax.axhline(.25,color='black',lw=1)
  if c['mode']<2:ax.axvline(.25,color='black',lw=1);ax.axvline(.75,color='black',lw=1)
  ax.set(xlim=(.2,.8),ylim=(.2,.6),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f'{1000*meta[j,1]:.1f} ms\nV/V0 = {tr[j,1]:.3f}')
  if c['mode']==3:ax.set(xlim=(.25,.7),ylim=(.38,.62))
 fig.colorbar(im,ax=axes,label='Liquid speed (m/s)',shrink=.65,extend='max');fig.suptitle(name+' | tracked particle layer'+(' | INCOMPLETE: '+status['error'][:55] if status['error'] else ''))
 fig.savefig(D/'figures'/f'{name}.png');plt.close(fig)
for family in ('column',):
 fig,axs=plt.subplots(2,2,figsize=(10.5,7),layout='constrained')
 for r in results:
  c=r['case'];name=c['id'];tr=traces[name]
  if c['mode']!=0 or name.endswith('-long'):continue
  axs[0,0].plot(tr[:,0]*1000,tr[:,1],label=name);axs[0,1].plot(tr[:,0]*1000,tr[:,2],label=name)
  if family=='column':axs[1,0].plot(tr[:,0]*1000,tr[:,7],label=name);axs[1,1].plot(tr[:,0]*1000,tr[:,4],label=name)
  else:axs[1,0].plot(tr[:,0]*1000,tr[:,11],label=name+' liquid');axs[1,1].plot(tr[:,0]*1000,tr[:,15]*1000,label=name)
  if family=='interaction' and c['mode']==3:axs[1,0].plot(tr[:,0]*1000,tr[:,12],'--',label=name+' solid')
 axs[0,0].set(ylabel='Represented liquid volume / initial');axs[0,1].set(ylabel='Liquid RMS speed (m/s)');axs[1,0].set(ylabel='Height above floor (m)' if family=='column' else 'Mean axial velocity (m/s)');axs[1,1].set(ylabel='Particle-footprint x extent (m)' if family=='column' else 'Axial COM reference error (mm)')
 for ax in axs.flat:ax.set_xlabel('Time (ms)');ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.savefig(D/'figures'/f'{family}-response.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
for name,tr in traces.items():
 if name.endswith('-long'):axs[0].plot(tr[:,0],tr[:,4]*100,label=name);axs[1].semilogy(tr[1:,0],tr[1:,2],label=name)
axs[0].set(xlabel='Time (s)',ylabel='Particle-footprint width (cm)',title='Longer settling comparison');axs[1].set(xlabel='Time (s)',ylabel='Liquid RMS speed (m/s)',title='Residual motion remains at one second')
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(D/'figures/settling-response.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
if 'wall-oblique' in traces:
 tr=traces['wall-oblique'];axs[0].plot(tr[:,0]*1000,tr[:,11],label='Tangential x');axs[0].plot(tr[:,0]*1000,tr[:,19],label='Normal y');axs[0].axhline(.5,color='grey',ls='--',label='Tangential reference')
for name in ('liquid-solid','liquid-solid-halfdt'):
 if name in traces:
  tr=traces[name];axs[1].plot(tr[:,0]*1000,tr[:,11],label=name+' liquid');axs[1].plot(tr[:,0]*1000,tr[:,12],'--',label=name+' solid')
axs[0].set(title='Oblique wall impact');axs[1].set(title='Liquid transfers motion to the solid')
for ax in axs:ax.set(xlabel='Time (ms)',ylabel='Mean velocity (m/s)');ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.savefig(D/'figures/interaction-response.png');plt.close(fig)
(D/'results.json').write_text(json.dumps(dict(cases=results,analysis_sha256=sha(Path(__file__)),software=dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__),raw_hashes_verified=True,volume_interpretation='Represented volume is not occupied bounding-box volume. Cumulative discarded expansion is repeated projection activity, not cumulative loss of distinct material.',late_window='Last 50ms available; incomplete runs are not compared as if they reached the requested end time.'),indent=2))

from pathlib import Path
import argparse,json,sys
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();C=R/'cases'/a.case;out=C/'derived';out.mkdir(exist_ok=True)
t=np.loadtxt(C/'raw/simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2);N=9950
assert (C/'raw/simulation.bin').stat().st_size==len(t)*N*38*8
d=np.memmap(C/'raw/simulation.bin',dtype='<f8',mode='r',shape=(len(t),N,38));q=np.load(C/'inputs/initial-points.npz');labels=q['labels'];mass=d[0,:,33].copy()
names=['B1','O2','U3','B4','O5','U6'];height=[];velocity=[];energy=[];gaps=[];finite=True;mass_ok=True;thermal_ok=True;solid=True;fp_error=0;maxspeed=0
for frame in d:
 finite &= bool(np.isfinite(frame).all());mass_ok &= bool(np.array_equal(frame[:,33],mass));thermal_ok &= bool(np.array_equal(frame[:,36],d[0,:,36]));solid &= bool((frame[:,35]==0).all())
 fp_error=max(fp_error,float(np.abs(frame[:,15:24].reshape(-1,3,3)-np.eye(3)).max()))
 maxspeed=max(maxspeed,float(np.linalg.norm(frame[:,3:6],axis=1).max()))
 height.append([np.average(frame[labels==l,1],weights=mass[labels==l])-.1875 for l in range(6)])
 velocity.append([np.average(frame[labels==l,4],weights=mass[labels==l]) for l in range(6)])
 gaps.append([float(frame[labels==l,1].min()-.1875-.005405405405405406/2) for l in range(6)])
 energy.append(float(np.sum(.5*mass*np.sum(frame[:,3:6]**2,axis=1))))
height=np.asarray(height);velocity=np.asarray(velocity);gaps=np.asarray(gaps);peaks={}
for i,name in enumerate(names):
 ix,_=find_peaks(height[:,i],prominence=.002,distance=3)
 peaks[name]=[{'time_s':float(t[j,1]),'centre_above_floor_m':float(height[j,i]),'minimum_particle_gap_m':float(gaps[j,i])} for j in ix if t[j,1]>.1]
fig,axes=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
for i,name in enumerate(names):axes[0].plot(t[:,1],height[:,i],label=name);axes[1].plot(t[:,1],velocity[:,i],label=name)
axes[0].set(xlabel='Time (s)',ylabel='Letter centre above floor (m)',title='Elastic drop and rebound')
axes[1].set(xlabel='Time (s)',ylabel='Mean vertical velocity (m/s)',xlim=(0,min(1,float(t[-1,1]))),title='First second: positive velocity is upward')
for ax in axes:ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
fig.savefig(out/'response.png',dpi=180);plt.close(fig)
np.savetxt(out/'letter-response.csv',np.column_stack([t[:,1],height,velocity,gaps,energy]),delimiter=',',header='time_s,'+','.join(n+'_centre_height_m' for n in names)+','+','.join(n+'_mean_vy_m_s' for n in names)+','+','.join(n+'_minimum_gap_m' for n in names)+',kinetic_J',comments='')
rec=json.loads((C/'record.json').read_text());status=dict(line.split('=',1) for line in (C/'raw/simulation.status.txt').read_text().splitlines())
result={'case':a.case,'particle_count':N,'saved_frames':len(t),'simulated_time_s':float(t[-1,1]),'requested_time_s':5,
 'completed_requested_duration':bool(rec.get('exit_code')==0 and abs(t[-1,1]-5)<1e-10),'wall_seconds':rec.get('wall_seconds'),
 'all_saved_values_finite':finite,'particle_masses_unchanged':mass_ok,'enthalpy_unchanged_every_saved_frame':thermal_ok,'all_particles_remain_solid':solid,'maximum_Fp_identity_error':fp_error,'maximum_saved_speed_m_s':maxspeed,
 'rebound_height_peaks':peaks,'peak_detection':'Centre-height peaks with prominence >= 0.002 m, at least 3 saved frames apart; not an analytic bounce count',
 'solver_status':status,'software':{'python':sys.version,'numpy':np.__version__,'matplotlib':matplotlib.__version__},
 'limitations':['Presentation elastic material, not calibrated rubber.','One shared mechanical grid; retaining planes match the scene.','Visible particle spheres mark saved sample centres.','No thermal solve, no phase change, and plastic projection is disabled.','The user chose to retain the existing contact model; rebounds lose amplitude and settle rather than maintaining a high restitution bounce.']}
(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

"""Measure and verify saved frames; preserve raw simulation output."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();case=ROOT/'cases'/a.case
raw=case/'raw';out=case/'derived';out.mkdir(exist_ok=True)
record=json.loads((case/'record.json').read_text());scene=json.loads((case/'inputs/scene.json').read_text())
times=np.loadtxt(raw/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
N=scene['particle_count'];size=(raw/'simulation.bin').stat().st_size
assert size==len(times)*N*38*8
data=np.memmap(raw/'simulation.bin',dtype='<f8',mode='r',shape=(len(times),N,38))
labels=np.load(case/'inputs/initial-points.npz')['labels'];names=['B1','O2','U3','B4','O5','U6']
fractions=[];heights=[];temperatures=[];speedmax=0.;bounds=np.array([[np.inf]*3,[-np.inf]*3]);mass=data[0,:,33].copy();finite=True;mass_constant=True
for frame in data:
 finite &= bool(np.isfinite(frame).all());mass_constant &= bool(np.array_equal(frame[:,33],mass))
 f=np.clip(frame[:,36]/scene['latent_heat_J_kg'],0,1)
 fractions.append([float(np.average(f[labels==l],weights=mass[labels==l])) for l in range(6)])
 heights.append([float(np.average(frame[labels==l,1],weights=mass[labels==l])) for l in range(6)])
 t=300+np.minimum(frame[:,36],0)/100+np.maximum(frame[:,36]-2000,0)/100
 temperatures.append([float(t.min()),float(np.average(t,weights=mass)),float(t.max())])
 speedmax=max(speedmax,float(np.linalg.norm(frame[:,3:6],axis=1).max()))
 bounds[0]=np.minimum(bounds[0],frame[:,:3].min(axis=0));bounds[1]=np.maximum(bounds[1],frame[:,:3].max(axis=0))
fractions=np.asarray(fractions);heights=np.asarray(heights);temperatures=np.asarray(temperatures)
crossings={}
for i,name in enumerate(names):
 crossings[name]={}
 for threshold in [.1,.5,.9]:
  hit=np.flatnonzero(fractions[:,i]>=threshold)
  crossings[name][str(threshold)]=float(times[hit[0],1]) if len(hit) else None
fig,axes=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
palette=['#355c9a','#287eac','#239a97','#b79736','#dd7131','#bc3c36']
for i,name in enumerate(names):
 axes[0].plot(times[:,1],fractions[:,i],label=name,color=palette[i],lw=2)
 axes[1].plot(times[:,1],heights[:,i]-.1875,label=name,color=palette[i],lw=2)
axes[0].set(xlabel='Simulation time (s)',ylabel='Mean melt fraction',ylim=(-.02,1.02),title='Letters labelled left to right: B1 O2 U3 B4 O5 U6')
axes[1].set(xlabel='Simulation time (s)',ylabel='Centre of mass above floor (m)',title='Vertical response from saved particles')
for ax in axes:ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
fig.savefig(out/'response.png',dpi=180);plt.close(fig)
np.savetxt(out/'letter-response.csv',np.column_stack([times[:,1],fractions,heights]),delimiter=',',header='time_s,'+','.join(n+'_melt_fraction' for n in names)+','+','.join(n+'_com_y_m' for n in names),comments='')
np.savetxt(out/'temperature-range.csv',np.column_stack([times[:,1],temperatures]),delimiter=',',header='time_s,min_K,mean_K,max_K',comments='')
summary={'case':a.case,'particle_count':N,'saved_frames':len(times),'fields':38,'simulated_time_s':float(times[-1,1]),
 'software':{'python':sys.version,'numpy':np.__version__,'matplotlib':matplotlib.__version__},
 'requested_time_s':scene['duration_s'],'completed_requested_duration':bool(record.get('exit_code')==0 and abs(times[-1,1]-scene['duration_s'])<1e-10),
 'wall_seconds':record.get('wall_seconds'),'all_saved_values_finite':finite,'particle_masses_unchanged':mass_constant,
 'total_mass_kg':float(mass.sum()),'temperature_min_K':float(temperatures[:,0].min()),'temperature_max_K':float(temperatures[:,2].max()),
 'maximum_saved_speed_m_s':speedmax,'position_bounds_m':bounds.tolist(),
 'letters_left_to_right':names,'final_letter_melt_fractions':dict(zip(names,fractions[-1].tolist())),
 'first_saved_threshold_crossing_s':crossings,
 'limitations':['Presentation demonstration, not a calibrated material prediction.','One shared mechanical field, matching the mould driver.','Particle spheres are display glyphs, not individual physical grains.','Threshold crossing times have the saved-frame time resolution; no interpolation.']}
if summary['temperature_max_K']>scene['floor_temperature']['right_K']+.01:summary['limitations'].append('Saved particle temperatures overshoot the hottest floor temperature; retain this numerical limitation.')
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
